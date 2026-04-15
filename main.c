// predator_prey.c
// Predator–Prey sim (raylib, C)
// - Dark world box + thicker border, pan (left-drag), zoom (wheel/+/-), pause (Space)
// - Outside-top-right "charts dock" with dark background + border:
//     Population + legend, and mini charts (Avg Speed / Size / Metabolism / Sense-vs-Avoid)
// - Evolution w/ mutation for speed, size, metabolism, move cost; prey avoid; predator sense;
//   predator extractCoeff (meal = prey.energy * extractCoeff, with a minimum floor)
// - Stats panel with separated "Genes" sub-box; wrapped/split labels; shows Generation & traits
//
// macOS build:
// clang predator_prey.c -o predator_prey \
//   -I/opt/homebrew/include -L/opt/homebrew/lib -lraylib -lm \
//   -framework Cocoa -framework IOKit -framework CoreVideo
// ./predator_prey

#include "raylib.h"
#include "raymath.h"
#include <stdlib.h>
#include <stdbool.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <stdio.h>
#include <sys/stat.h>
#include <mach-o/dyld.h>
#include <libgen.h>

// ----------------------------- Window & World ------------------------------
#define SCREEN_W 1400
#define SCREEN_H 900
#define WORLD_W  3200.0f
#define WORLD_H  2000.0f
static const Rectangle WORLD = {0, 0, WORLD_W, WORLD_H};
static const int WORLD_BORDER_PX = 12;

// ----------------------------- Defaults & Ranges ---------------------------
#define BASE_RADIUS              8.5f
#define MIN_RADIUS               6.0f
#define MAX_RADIUS               14.0f

// Prey base (used for trait scaling)
#define BASE_SPEED_PREY          125.0f
#define BASE_METAB_PREY          0.75f
#define BASE_MOVECOST_PREY       0.055f
#define BASE_RESTGAIN_PREY       9.0f

// Predator base (rebalanced to prevent die-off)
#define BASE_SPEED_PRED          190.0f
#define BASE_METAB_PRED          3.6f    // was 5.0
#define BASE_MOVECOST_PRED       0.08f   // was 0.10
#define BASE_EXTRACT_COEFF       0.85f   // was 0.60

// Meal floor so low-energy prey still give something
#define MIN_MEAL_GAIN            35.0f

// Mutation (percent deltas)
#define MUT_RATE_SPEED           0.12f
#define MUT_RATE_RADIUS          0.10f
#define MUT_RATE_EXTRACT         0.10f

// Boids-lite (prey)
#define BOIDS_SEP_RADIUS         44.0f
#define BOIDS_ALIGN_RADIUS       72.0f
#define BOIDS_COH_RADIUS         95.0f
#define BOIDS_SEP_WEIGHT         145.0f
#define BOIDS_ALIGN_WEIGHT       18.0f
#define BOIDS_COH_WEIGHT         12.0f

// Wander / friction
#define PREY_WANDER_JITTER       40.0f
#define PRED_WANDER_JITTER       65.0f
#define PREY_FRICTION            0.96f
#define PRED_FRICTION            0.96f
#define PREY_SLOW_SPEED          18.0f
#define PREY_REST_REGEN_FACTOR   0.65f

// Reproduction
#define PREY_REPRO_THRESHOLD     110.0f
#define PREY_REPRO_AGE           30.0f   // seconds survived before splitting
#define PREY_REPRO_COOLDOWN      4.0f
#define PREY_SPLIT_FRACTION      0.5f

#define PRED_REPRO_THRESHOLD     120.0f   // was 240
#define PRED_REPRO_COOLDOWN      6.0f
#define PRED_SPLIT_FRACTION      0.5f

// Spawn
#define START_PREY               420
#define START_PRED               35
#define MAX_PREY                6000
#define MAX_PRED                6000
#define START_ENERGY_PREY        60.0f
#define START_ENERGY_PRED        120.0f

// Camera
#define KEYBOARD_PAN_SPEED       1100.0f
#define ZOOM_STEP                0.15f
#define ZOOM_MIN                 0.15f
#define ZOOM_MAX                 4.5f

// Grid (prey)
#define CELL_SIZE                70.0f
#define COLLISION_ITERATIONS     5

// Sampling / charts
#define SAMPLE_CAP               1800
#define SAMPLE_INTERVAL          0.2f

// ----------------------------- RNG ----------------------------------------
static inline float frand(void){ return (float)rand()/(float)RAND_MAX; }
static inline float frand_range(float a, float b){ return a + (b - a) * frand(); }
static inline float frand_pm(float mag){ return (frand()*2.0f - 1.0f) * mag; } // ±mag

static float clampf(float v, float lo, float hi){ return (v<lo)?lo: (v>hi)?hi:v; }

// --------------------------- Neural Brain ---------------------------------
// Raycasts: prey = 12 rays × 250° FOV, pred = 8 rays × 90° FOV
// Each ray → 2 values (hitPrey, hitPred) + 1 energy = total inputs
#define PREY_RAY_COUNT        12
#define PRED_RAY_COUNT        8
#define PREY_RAY_FOV_DEG      250.0f
#define PRED_RAY_FOV_DEG      90.0f
#define PREY_RAY_RANGE        200.0f
#define PRED_RAY_RANGE        500.0f
#define PREY_BRAIN_INPUTS     (PREY_RAY_COUNT * 2 + 1)   // 25
#define PRED_BRAIN_INPUTS     (PRED_RAY_COUNT * 2 + 1)   // 17
#define BRAIN_MAX_INPUTS      PREY_BRAIN_INPUTS           // 25
#define BRAIN_MAX_HIDDEN      8
#define BRAIN_MAX_LAYERS      3
#define BRAIN_OUTPUTS         2
#define BRAIN_INIT_HIDDEN     6
#define BRAIN_MUTATION_CHANCE 0.12f
#define BRAIN_MUTATION_STEP   0.35f
#define BRAIN_ADD_LAYER_CHANCE 0.02f
#define PRED_DIGESTION_TIME   0.5f
#define PREY_NEIGHBOR_RADIUS  100.0f
#define PREY_BRAIN_ACCEL      230.0f
#define PRED_BRAIN_ACCEL      260.0f

// Multi-layer brain: 1-3 hidden layers, each up to BRAIN_MAX_HIDDEN nodes
typedef struct {
    int numInputs;
    int numLayers;                                              // 1..BRAIN_MAX_LAYERS
    int layerSize[BRAIN_MAX_LAYERS];                           // nodes in each hidden layer
    float wIn[BRAIN_MAX_HIDDEN][BRAIN_MAX_INPUTS];             // input  → hidden[0]
    float wH[BRAIN_MAX_LAYERS-1][BRAIN_MAX_HIDDEN][BRAIN_MAX_HIDDEN]; // hidden[l] → hidden[l+1]
    float wOut[BRAIN_OUTPUTS][BRAIN_MAX_HIDDEN];               // last hidden → output
    float biasH[BRAIN_MAX_LAYERS][BRAIN_MAX_HIDDEN];
    float biasOut[BRAIN_OUTPUTS];
} Brain;

static float BrainRandWeight(void){ return frand_pm(1.0f); }

static void BrainInit(Brain* b, int inputs){
    memset(b, 0, sizeof(*b));
    b->numInputs  = inputs;
    b->numLayers  = 1;
    b->layerSize[0] = BRAIN_INIT_HIDDEN;
    for (int n=0; n<BRAIN_INIT_HIDDEN; n++){
        b->biasH[0][n] = BrainRandWeight();
        for (int j=0; j<inputs; j++) b->wIn[n][j] = BrainRandWeight();
    }
    for (int o=0; o<BRAIN_OUTPUTS; o++){
        b->biasOut[o] = BrainRandWeight();
        for (int n=0; n<BRAIN_INIT_HIDDEN; n++) b->wOut[o][n] = BrainRandWeight();
    }
}

static float BrainMutateValue(float v){
    v += frand_pm(BRAIN_MUTATION_STEP * 0.25f);
    if (frand() < BRAIN_MUTATION_CHANCE) v += frand_pm(BRAIN_MUTATION_STEP);
    return v;
}

static void BrainMutateFromParent(const Brain* p, Brain* c){
    *c = *p;
    // Mutate input → first hidden
    for (int n=0; n<c->layerSize[0]; n++){
        c->biasH[0][n] = BrainMutateValue(p->biasH[0][n]);
        for (int j=0; j<c->numInputs; j++) c->wIn[n][j] = BrainMutateValue(p->wIn[n][j]);
    }
    // Mutate hidden-to-hidden layers
    for (int l=1; l<c->numLayers; l++){
        for (int n=0; n<c->layerSize[l]; n++){
            c->biasH[l][n] = BrainMutateValue(p->biasH[l][n]);
            for (int k=0; k<c->layerSize[l-1]; k++)
                c->wH[l-1][n][k] = BrainMutateValue(p->wH[l-1][n][k]);
        }
    }
    // Mutate output
    int lastL = c->numLayers - 1;
    for (int o=0; o<BRAIN_OUTPUTS; o++){
        c->biasOut[o] = BrainMutateValue(p->biasOut[o]);
        for (int n=0; n<c->layerSize[lastL]; n++) c->wOut[o][n] = BrainMutateValue(p->wOut[o][n]);
    }
    // Maybe grow a new hidden layer (near-identity init so it doesn't break the net)
    if (c->numLayers < BRAIN_MAX_LAYERS && frand() < BRAIN_ADD_LAYER_CHANCE){
        int newL    = c->numLayers;
        int prevSz  = c->layerSize[newL - 1];
        int newSz   = prevSz; // same width
        c->layerSize[newL] = newSz;
        for (int n=0; n<newSz; n++){
            c->biasH[newL][n] = frand_pm(0.1f);
            for (int k=0; k<prevSz; k++)
                c->wH[newL-1][n][k] = (n==k) ? 1.0f + frand_pm(0.1f) : frand_pm(0.1f);
        }
        c->numLayers = newL + 1;
    }
}

static void BrainEvaluate(const Brain* b, const float* inputs, float* outputs){
    float h[BRAIN_MAX_LAYERS][BRAIN_MAX_HIDDEN] = {{0}};
    // Layer 0: inputs → hidden[0]
    for (int n=0; n<b->layerSize[0]; n++){
        float sum = b->biasH[0][n];
        for (int j=0; j<b->numInputs; j++) sum += b->wIn[n][j] * inputs[j];
        h[0][n] = tanhf(sum);
    }
    // Layers 1..numLayers-1
    for (int l=1; l<b->numLayers; l++){
        for (int n=0; n<b->layerSize[l]; n++){
            float sum = b->biasH[l][n];
            for (int k=0; k<b->layerSize[l-1]; k++) sum += b->wH[l-1][n][k] * h[l-1][k];
            h[l][n] = tanhf(sum);
        }
    }
    // Output
    int lastL = b->numLayers - 1;
    for (int o=0; o<BRAIN_OUTPUTS; o++){
        float sum = b->biasOut[o];
        for (int n=0; n<b->layerSize[lastL]; n++) sum += b->wOut[o][n] * h[lastL][n];
        outputs[o] = tanhf(sum);
    }
}

static float SignedFromRatio(float ratio){ return clampf(ratio, 0.0f, 1.0f)*2.0f - 1.0f; }
static float SignedFromValue(float value, float max){ return (max>0.0f) ? SignedFromRatio(value/max) : 0.0f; }

static Color BrainValueColor(float v){
    float t = clampf(fabsf(v), 0.0f, 1.0f);
    unsigned char intensity = (unsigned char)(80 + 175.0f * t);
    if (v >= 0.0f){
        return (Color){ (unsigned char)(60 + (1.0f - t)*40.0f), intensity, (unsigned char)(80 + (1.0f - t)*30.0f), 235 };
    } else {
        return (Color){ intensity, (unsigned char)(60 + (1.0f - t)*30.0f), (unsigned char)(60 + (1.0f - t)*30.0f), 235 };
    }
}

static void ClampToWorld(Vector2* pos, float radius){
    pos->x = clampf(pos->x, WORLD.x + radius, WORLD.x + WORLD.width - radius);
    pos->y = clampf(pos->y, WORLD.y + radius, WORLD.y + WORLD.height - radius);
}

static void DrawBrainActivationBar(float x, float y, float width, float height, float value){
    Rectangle bg = { x, y, width, height };
    DrawRectangleRec(bg, (Color){30,30,30,180});
    DrawRectangleLinesEx(bg, 1.0f, (Color){120,120,120,200});
    float mid = x + width * 0.5f;
    DrawLine((int)mid, (int)y, (int)mid, (int)(y + height), (Color){140,140,140,220});

    float v = clampf(value, -1.0f, 1.0f);
    if (v > 0.001f){
        float w = (width * 0.5f) * v;
        Rectangle fill = { mid, y, w, height };
        DrawRectangleRec(fill, BrainValueColor(v));
    } else if (v < -0.001f){
        float w = (width * 0.5f) * -v;
        Rectangle fill = { mid - w, y, w, height };
        DrawRectangleRec(fill, BrainValueColor(v));
    }

    DrawText(TextFormat("%+.2f", value), (int)(x + width + 6), (int)(y + height*0.1f), 14, RAYWHITE);
}

// brainScrollY: pixels scrolled in the brain inspector panel (file-level so main can drive it)
static float brainScrollY = 0.0f;

static void DrawBrainInspector(Rectangle box,
                               const char* const* labels,
                               int labelCount,
                               const float* inputs,
                               int inputCount,
                               Vector2 rawOut,
                               Vector2 accel,
                               float accelScale,
                               int fontTitle,
                               int fontSmall){
    DrawRectangleRec(box, Fade(BLACK, 0.35f));
    DrawRectangleLinesEx(box, 1.5f, (Color){220,220,220,200});

    // Scissor to clip scrolled content inside box
    BeginScissorMode((int)box.x, (int)box.y, (int)box.width, (int)box.height);

    float x = box.x + 10.0f;
    float y = box.y + 8.0f - brainScrollY;   // offset by scroll
    float barWidth = box.width - 120.0f;
    float barHeight = fontSmall + 2.0f;

    DrawText("Brain", (int)x, (int)y, fontTitle, RAYWHITE);
    y += fontTitle + 4.0f;

    DrawText("Outputs", (int)x, (int)y, fontSmall, RAYWHITE); y += fontSmall + 4.0f;
    DrawText("Steer X", (int)x, (int)y, fontSmall, RAYWHITE);
    DrawBrainActivationBar(x + 90.0f, y, barWidth, barHeight, clampf(rawOut.x, -1.0f, 1.0f));
    y += barHeight + 4.0f;
    DrawText("Steer Y", (int)x, (int)y, fontSmall, RAYWHITE);
    DrawBrainActivationBar(x + 90.0f, y, barWidth, barHeight, clampf(rawOut.y, -1.0f, 1.0f));
    y += barHeight + 6.0f;

    float accelNormX = (accelScale > 0.0f) ? clampf(accel.x / accelScale, -1.0f, 1.0f) : 0.0f;
    float accelNormY = (accelScale > 0.0f) ? clampf(accel.y / accelScale, -1.0f, 1.0f) : 0.0f;
    DrawText("Applied", (int)x, (int)y, fontSmall, RAYWHITE); y += fontSmall + 4.0f;
    DrawText("Accel X", (int)x, (int)y, fontSmall, RAYWHITE);
    DrawBrainActivationBar(x + 90.0f, y, barWidth, barHeight, accelNormX);
    y += barHeight + 4.0f;
    DrawText("Accel Y", (int)x, (int)y, fontSmall, RAYWHITE);
    DrawBrainActivationBar(x + 90.0f, y, barWidth, barHeight, accelNormY);
    y += barHeight + 8.0f;

    DrawText("Inputs", (int)x, (int)y, fontSmall, RAYWHITE); y += fontSmall + 4.0f;
    int show = inputCount < labelCount ? inputCount : labelCount;
    for (int i=0;i<show;i++){
        const char* label = (labels && i<labelCount) ? labels[i] : "input";
        DrawText(TextFormat("%s", label), (int)x, (int)y, fontSmall, RAYWHITE);
        DrawBrainActivationBar(x + 90.0f, y, barWidth, barHeight, clampf(inputs[i], -1.0f, 1.0f));
        y += barHeight + 4.0f;
    }

    // Scroll indicator dots (right edge)
    if (brainScrollY > 2.0f)
        DrawText("^", (int)(box.x + box.width - 18), (int)(box.y + 4), fontSmall, (Color){200,200,200,200});
    DrawText("v", (int)(box.x + box.width - 18), (int)(box.y + box.height - fontSmall - 4), fontSmall, (Color){200,200,200,200});

    EndScissorMode();
}


// ----------------------------- Entities -----------------------------------
typedef struct {
    int id, generation;
    Vector2 pos, vel;
    // Traits (heritable)
    float radius;
    float maxSpeed;
    float baseMetab;
    float moveCost;
    float restGain;     // derived from speed/size
    // Life state
    float energy, reproCooldown, age;
    int children;
    bool alive;
    Brain brain;
    float brainInputs[BRAIN_MAX_INPUTS];
    int brainInputCount;
    Vector2 brainRawOutput;
    Vector2 brainAccel;
} Prey;

typedef struct {
    int id, generation;
    Vector2 pos, vel;
    // Traits (heritable)
    float radius;
    float maxSpeed;
    float baseMetab;
    float moveCost;
    float extractCoeff;  // trait: energy gained = max(prey.energy * extractCoeff, MIN_MEAL_GAIN)
    // Life state
    float energy, reproCooldown, age;
    float lastMealEnergy;
    float timeSinceMeal;
    float digestionTimer; // cooldown after eating; eating during this gives no energy
    int eaten, children;
    bool alive;
    Brain brain;
    float brainInputs[BRAIN_MAX_INPUTS];
    int brainInputCount;
    Vector2 brainRawOutput;
    Vector2 brainAccel;
} Predator;

static int NEXT_PREY_ID = 1;
static int NEXT_PRED_ID = 1;

// ------------------------ Dynamic Array Helpers ----------------------------
typedef struct { Prey* data; int count, cap; } PreyVec;
typedef struct { Predator* data; int count, cap; } PredVec;

static void PreyVecInit(PreyVec* v, int cap){
    if (cap > MAX_PREY) cap = MAX_PREY;
    v->data=(Prey*)malloc(sizeof(Prey)*cap);
    v->count=0;
    v->cap=cap;
}
static void PredVecInit(PredVec* v, int cap){
    if (cap > MAX_PRED) cap = MAX_PRED;
    v->data=(Predator*)malloc(sizeof(Predator)*cap);
    v->count=0;
    v->cap=cap;
}
static void PreyVecFree(PreyVec* v){ free(v->data); v->data=NULL; v->count=v->cap=0; }
static void PredVecFree(PredVec* v){ free(v->data); v->data=NULL; v->count=v->cap=0; }
static void PreyVecEnsure(PreyVec* v, int need){
    if (need > MAX_PREY) need = MAX_PREY;
    if (need > v->cap){
        int newCap = v->cap*2 > need ? v->cap*2 : need;
        if (newCap > MAX_PREY) newCap = MAX_PREY;
        v->data = (Prey*)realloc(v->data, sizeof(Prey)*newCap);
        v->cap = newCap;
    }
}
static void PredVecEnsure(PredVec* v, int need){
    if (need > MAX_PRED) need = MAX_PRED;
    if (need > v->cap){
        int newCap = v->cap*2 > need ? v->cap*2 : need;
        if (newCap > MAX_PRED) newCap = MAX_PRED;
        v->data = (Predator*)realloc(v->data, sizeof(Predator)*newCap);
        v->cap = newCap;
    }
}
static int  PreyPush(PreyVec* v, Prey p){
    if (v->count >= MAX_PREY) return -1;
    PreyVecEnsure(v, v->count+1);
    if (v->count >= v->cap) return -1;
    v->data[v->count] = p;
    return v->count++;
}
static int  PredPush(PredVec* v, Predator p){
    if (v->count >= MAX_PRED) return -1;
    PredVecEnsure(v, v->count+1);
    if (v->count >= v->cap) return -1;
    v->data[v->count] = p;
    return v->count++;
}

static PreyVec PREY;
static PredVec PRED;

// ----------------------- Utility Movement ---------------------------------
static void LimitVelocity(Vector2* v, float maxSp){
    float sp = Vector2Length(*v);
    if (sp > maxSp && sp>0) *v = Vector2Scale(Vector2Normalize(*v), maxSp);
}
static void BounceOffWalls(Vector2* pos, Vector2* vel, float r){
    if (pos->x - r < WORLD.x){ pos->x = WORLD.x + r; vel->x = fabsf(vel->x); }
    else if (pos->x + r > WORLD.x + WORLD.width){ pos->x = WORLD.x + WORLD.width - r; vel->x = -fabsf(vel->x); }
    if (pos->y - r < WORLD.y){ pos->y = WORLD.y + r; vel->y = fabsf(vel->y); }
    else if (pos->y + r > WORLD.y + WORLD.height){ pos->y = WORLD.y + WORLD.height - r; vel->y = -fabsf(vel->y); }
}

// -------------------- Spatial Grid (prey only, per-frame) ------------------
static int GRID_COLS, GRID_ROWS, GRID_CELLS;
static int *cellCounts=NULL, *cellStarts=NULL, *cellWrite=NULL, *preyIndices=NULL;
static int preyIndicesCap=0;
static int *predCellCounts=NULL, *predCellStarts=NULL, *predCellWrite=NULL, *predIndices=NULL;
static int predIndicesCap=0;

static inline int CellIndexFromWorld(float x, float y){
    int cx = (int)floorf((x - WORLD.x)/CELL_SIZE);
    int cy = (int)floorf((y - WORLD.y)/CELL_SIZE);
    if (cx < 0) cx=0; if (cy < 0) cy=0;
    if (cx >= GRID_COLS) cx = GRID_COLS-1;
    if (cy >= GRID_ROWS) cy = GRID_ROWS-1;
    return cy*GRID_COLS + cx;
}
static inline void CellRangeForCircle(Vector2 p, float rad, int* cx0,int* cy0,int* cx1,int* cy1){
    *cx0 = (int)floorf((p.x - rad - WORLD.x)/CELL_SIZE); if (*cx0<0) *cx0=0;
    *cy0 = (int)floorf((p.y - rad - WORLD.y)/CELL_SIZE); if (*cy0<0) *cy0=0;
    *cx1 = (int)floorf((p.x + rad - WORLD.x)/CELL_SIZE); if (*cx1>=GRID_COLS) *cx1=GRID_COLS-1;
    *cy1 = (int)floorf((p.y + rad - WORLD.y)/CELL_SIZE); if (*cy1>=GRID_ROWS) *cy1=GRID_ROWS-1;
}
static void BuildPreyGrid(void){
    memset(cellCounts, 0, sizeof(int)*GRID_CELLS);
    for (int i=0;i<PREY.count;i++){
        if (!PREY.data[i].alive) continue;
        int cid = CellIndexFromWorld(PREY.data[i].pos.x, PREY.data[i].pos.y);
        cellCounts[cid]++;
    }
    int sum=0;
    for (int c=0;c<GRID_CELLS;c++){ cellStarts[c]=sum; sum += cellCounts[c]; }
    if (sum > preyIndicesCap){ preyIndicesCap = (sum*3)/2 + 64; preyIndices=(int*)realloc(preyIndices,sizeof(int)*preyIndicesCap); }
    for (int c=0;c<GRID_CELLS;c++) cellWrite[c]=cellStarts[c];
    for (int i=0;i<PREY.count;i++){
        if (!PREY.data[i].alive) continue;
        int cid = CellIndexFromWorld(PREY.data[i].pos.x, PREY.data[i].pos.y);
        preyIndices[cellWrite[cid]++] = i;
    }
}

static void BuildPredGrid(void){
    memset(predCellCounts, 0, sizeof(int)*GRID_CELLS);
    for (int i=0;i<PRED.count;i++){
        if (!PRED.data[i].alive) continue;
        int cid = CellIndexFromWorld(PRED.data[i].pos.x, PRED.data[i].pos.y);
        predCellCounts[cid]++;
    }
    int sum=0;
    for (int c=0;c<GRID_CELLS;c++){ predCellStarts[c]=sum; sum += predCellCounts[c]; }
    if (sum > predIndicesCap){ predIndicesCap = (sum*3)/2 + 32; predIndices=(int*)realloc(predIndices,sizeof(int)*predIndicesCap); }
    for (int c=0;c<GRID_CELLS;c++) predCellWrite[c]=predCellStarts[c];
    for (int i=0;i<PRED.count;i++){
        if (!PRED.data[i].alive) continue;
        int cid = CellIndexFromWorld(PRED.data[i].pos.x, PRED.data[i].pos.y);
        predIndices[predCellWrite[cid]++] = i;
    }
}

// ------------------------- Trait Helpers / Mutation ------------------------
static void PreyRecomputeEnergyParams(Prey* e){
    float spScale = e->maxSpeed / BASE_SPEED_PREY;
    float rScale  = e->radius   / BASE_RADIUS;
    e->baseMetab  = BASE_METAB_PREY    * powf(spScale, 0.6f) * powf(rScale, 0.9f);
    e->moveCost   = BASE_MOVECOST_PREY * powf(spScale, 0.5f);
    e->restGain   = BASE_RESTGAIN_PREY * powf(1.0f/spScale, 0.25f) * powf(1.0f/rScale, 0.15f);
}
static void PredRecomputeEnergyParams(Predator* e){
    float spScale = e->maxSpeed / BASE_SPEED_PRED;
    float rScale  = e->radius   / BASE_RADIUS;
    e->baseMetab  = BASE_METAB_PRED    * powf(spScale, 0.6f) * powf(rScale, 0.9f);
    e->moveCost   = BASE_MOVECOST_PRED * powf(spScale, 0.5f);
}

static void MutatePreyFromParent(const Prey* p, Prey* c){
    *c = *p;
    c->id = NEXT_PREY_ID++;
    c->generation = p->generation + 1;
    c->children = 0; c->age = 0; c->alive = true;
    c->reproCooldown = frand_range(0.0f, PREY_REPRO_COOLDOWN);

    c->maxSpeed    = clampf(p->maxSpeed * (1.0f + frand_pm(MUT_RATE_SPEED)), 70.0f, 230.0f);
    c->radius      = clampf(p->radius   * (1.0f + frand_pm(MUT_RATE_RADIUS)), MIN_RADIUS, MAX_RADIUS);

    PreyRecomputeEnergyParams(c);
    BrainMutateFromParent(&p->brain, &c->brain);
    c->brainInputCount = 0;
    c->brainRawOutput = (Vector2){0,0};
    c->brainAccel = (Vector2){0,0};
    memset(c->brainInputs, 0, sizeof(c->brainInputs));
}

static void MutatePredFromParent(const Predator* p, Predator* c){
    *c = *p;
    c->id = NEXT_PRED_ID++;
    c->generation = p->generation + 1;
    c->children = 0; c->age = 0; c->eaten=0; c->alive = true;
    c->reproCooldown = frand_range(0.0f, PRED_REPRO_COOLDOWN);

    c->maxSpeed    = clampf(p->maxSpeed * (1.0f + frand_pm(MUT_RATE_SPEED)), 110.0f, 260.0f);
    c->radius      = clampf(p->radius   * (1.0f + frand_pm(MUT_RATE_RADIUS)), MIN_RADIUS, MAX_RADIUS);
    c->extractCoeff= clampf(p->extractCoeff * (1.0f + frand_pm(MUT_RATE_EXTRACT)), 0.4f, 1.2f);

    PredRecomputeEnergyParams(c);
    BrainMutateFromParent(&p->brain, &c->brain);
    c->lastMealEnergy = 0.0f;
    c->timeSinceMeal = 0.0f;
    c->digestionTimer = 0.0f;
    c->brainInputCount = 0;
    c->brainRawOutput = (Vector2){0,0};
    c->brainAccel = (Vector2){0,0};
    memset(c->brainInputs, 0, sizeof(c->brainInputs));
}

// ---------------------------- Spawning ------------------------------------
static void SpawnPreyAt(Vector2 p, float energy){
    Prey pr = {0};
    pr.id = NEXT_PREY_ID++;
    pr.generation = 0;
    pr.pos = p;
    pr.vel = (Vector2){ frand_range(-40,40), frand_range(-40,40) };
    pr.radius = BASE_RADIUS;
    pr.maxSpeed = BASE_SPEED_PREY;
    PreyRecomputeEnergyParams(&pr);
    pr.energy = energy;
    pr.reproCooldown = frand_range(0.0f, PREY_REPRO_COOLDOWN);
    pr.age = 0.0f; pr.children=0; pr.alive=true;
    BrainInit(&pr.brain, PREY_BRAIN_INPUTS);
    pr.brainInputCount = 0;
    pr.brainRawOutput = (Vector2){0,0};
    pr.brainAccel = (Vector2){0,0};
    memset(pr.brainInputs, 0, sizeof(pr.brainInputs));
    PreyPush(&PREY, pr);
}
static void SpawnPredAt(Vector2 p, float energy){
    Predator pd = {0};
    pd.id = NEXT_PRED_ID++;
    pd.generation = 0;
    pd.pos = p;
    pd.vel = (Vector2){ frand_range(-30,30), frand_range(-30,30) };
    pd.radius = BASE_RADIUS;
    pd.maxSpeed = BASE_SPEED_PRED;
    pd.extractCoeff = BASE_EXTRACT_COEFF;
    PredRecomputeEnergyParams(&pd);
    pd.energy = energy;
    pd.reproCooldown = frand_range(0.0f, PRED_REPRO_COOLDOWN);
    pd.age = 0.0f; pd.eaten=0; pd.children=0; pd.lastMealEnergy=0.0f; pd.timeSinceMeal=0.0f; pd.digestionTimer=0.0f; pd.alive=true;
    BrainInit(&pd.brain, PRED_BRAIN_INPUTS);
    pd.brainInputCount = 0;
    pd.brainRawOutput = (Vector2){0,0};
    pd.brainAccel = (Vector2){0,0};
    memset(pd.brainInputs, 0, sizeof(pd.brainInputs));
    PredPush(&PRED, pd);
}
static void InitPopulation(void){
    PREY.count = PRED.count = 0;
    for (int i=0;i<START_PREY && PREY.count < MAX_PREY;i++){
        Vector2 p = { frand_range(WORLD.x+30, WORLD.x+WORLD.width-30),
                      frand_range(WORLD.y+30, WORLD.y+WORLD.height-30) };
        SpawnPreyAt(p, START_ENERGY_PREY);
        if (PREY.count >= MAX_PREY) break;
    }
    for (int i=0;i<START_PRED && PRED.count < MAX_PRED;i++){
        Vector2 p = { frand_range(WORLD.x+30, WORLD.x+WORLD.width-30),
                      frand_range(WORLD.y+30, WORLD.y+WORLD.height-30) };
        SpawnPredAt(p, START_ENERGY_PRED);
        if (PRED.count >= MAX_PRED) break;
    }
}

// --------------------------- AI Helpers & GC -------------------------------
static int FindNearestPredator(Vector2 from, float maxR2){
    int best=-1; float bd2 = maxR2;
    for (int i=0;i<PRED.count;i++){
        if (!PRED.data[i].alive) continue;
        float d2 = Vector2DistanceSqr(from, PRED.data[i].pos);
        if (d2<bd2){ bd2=d2; best=i; }
    }
    return best;
}
static void RemoveDeadCompacting(void){
    int i=0;
    while (i<PREY.count){ if (!PREY.data[i].alive){ PREY.data[i]=PREY.data[PREY.count-1]; PREY.count--; } else i++; }
    i=0;
    while (i<PRED.count){ if (!PRED.data[i].alive){ PRED.data[i]=PRED.data[PRED.count-1]; PRED.count--; } else i++; }
}

// -------------------- Raycast helper ---------------------------------------
// Returns normalized hit distance [0=nothing, 1=right on top] for the nearest
// circle of the given set that intersects the ray (origin, dir, maxLen).
static float RaycastCircles(Vector2 origin, Vector2 dir, float maxLen,
                             int* indices, int indexCount,
                             Vector2* positions, float* radii){
    float best = maxLen;
    for (int k=0; k<indexCount; k++){
        int j = indices[k];
        Vector2 v = Vector2Subtract(positions[j], origin);
        float t = v.x*dir.x + v.y*dir.y;
        if (t < 0.0f || t > maxLen) continue;
        float d2 = Vector2LengthSqr(v) - t*t;
        float r = radii[j];
        if (d2 <= r*r){
            float tHit = t - sqrtf(r*r - d2);
            if (tHit < 0.0f) tHit = 0.0f;
            if (tHit < best) best = tHit;
        }
    }
    return (best < maxLen) ? (1.0f - best/maxLen) : 0.0f;
}

// Pre-built flat arrays for raycast position/radius lookups (rebuilt each frame)
static Vector2 preyPos[MAX_PREY];
static float   preyRad[MAX_PREY];
static Vector2 predPos[MAX_PRED];
static float   predRad[MAX_PRED];
static int     preyAliveIdx[MAX_PREY], preyAliveCount = 0;
static int     predAliveIdx[MAX_PRED], predAliveCount = 0;

static void BuildRaycastArrays(void){
    preyAliveCount = 0;
    for (int i=0;i<PREY.count;i++){
        if (!PREY.data[i].alive) continue;
        preyPos[i] = PREY.data[i].pos;
        preyRad[i] = PREY.data[i].radius;
        preyAliveIdx[preyAliveCount++] = i;
    }
    predAliveCount = 0;
    for (int i=0;i<PRED.count;i++){
        if (!PRED.data[i].alive) continue;
        predPos[i] = PRED.data[i].pos;
        predRad[i] = PRED.data[i].radius;
        predAliveIdx[predAliveCount++] = i;
    }
}

// Gather entity indices within a circle using the spatial grid
static int GatherPreyInRadius(Vector2 center, float r, int* out, int maxOut, int excludeSelf){
    int n=0;
    int cx0,cy0,cx1,cy1; CellRangeForCircle(center, r, &cx0,&cy0,&cx1,&cy1);
    float r2 = r*r;
    for (int cy=cy0; cy<=cy1 && n<maxOut; cy++){
        for (int cx=cx0; cx<=cx1 && n<maxOut; cx++){
            int cid=cy*GRID_COLS+cx;
            int start=cellStarts[cid], cnt=cellCounts[cid];
            for (int k=0;k<cnt && n<maxOut;k++){
                int j=preyIndices[start+k];
                if (j==excludeSelf || !PREY.data[j].alive) continue;
                if (Vector2DistanceSqr(center, PREY.data[j].pos)<=r2) out[n++]=j;
            }
        }
    }
    return n;
}
static int GatherPredInRadius(Vector2 center, float r, int* out, int maxOut, int excludeSelf){
    int n=0;
    int cx0,cy0,cx1,cy1; CellRangeForCircle(center, r, &cx0,&cy0,&cx1,&cy1);
    float r2 = r*r;
    for (int cy=cy0; cy<=cy1 && n<maxOut; cy++){
        for (int cx=cx0; cx<=cx1 && n<maxOut; cx++){
            int cid=cy*GRID_COLS+cx;
            int start=predCellStarts[cid], cnt=predCellCounts[cid];
            for (int k=0;k<cnt && n<maxOut;k++){
                int j=predIndices[start+k];
                if (j==excludeSelf || !PRED.data[j].alive) continue;
                if (Vector2DistanceSqr(center, PRED.data[j].pos)<=r2) out[n++]=j;
            }
        }
    }
    return n;
}

// --------------------------- Update: Prey ----------------------------------
static void UpdatePrey(float dt){
    BuildPreyGrid();
    BuildPredGrid();

    static int nearbyPrey[512], nearbyPred[128];

    for (int i=0;i<PREY.count;i++){
        Prey* pr = &PREY.data[i];
        if (!pr->alive) continue;
        pr->age += dt;

        // Facing direction from velocity
        float heading = 0.0f;
        float spd = Vector2Length(pr->vel);
        if (spd > 1.0f) heading = atan2f(pr->vel.y, pr->vel.x);

        // Gather nearby entities for raycasting
        float fovRad = PREY_RAY_FOV_DEG * DEG2RAD;
        int npCnt = GatherPreyInRadius(pr->pos, PREY_RAY_RANGE, nearbyPrey, 512, i);
        int npdCnt= GatherPredInRadius(pr->pos, PREY_RAY_RANGE, nearbyPred, 128, -1);

        // Build inputs: PREY_RAY_COUNT rays × 2 values + energy
        float inputs[PREY_BRAIN_INPUTS];
        int in = 0;
        for (int r=0; r<PREY_RAY_COUNT; r++){
            float angle = heading - fovRad*0.5f + fovRad*(float)r/(float)(PREY_RAY_COUNT-1);
            Vector2 dir = { cosf(angle), sinf(angle) };
            inputs[in++] = RaycastCircles(pr->pos, dir, PREY_RAY_RANGE, nearbyPrey, npCnt, preyPos, preyRad);
            inputs[in++] = RaycastCircles(pr->pos, dir, PREY_RAY_RANGE, nearbyPred, npdCnt, predPos, predRad);
        }
        inputs[in++] = SignedFromValue(pr->energy, PREY_REPRO_THRESHOLD * 1.4f);

        float outputs[BRAIN_OUTPUTS];
        BrainEvaluate(&pr->brain, inputs, outputs);

        bool canMove = (pr->energy > 0.0f);
        Vector2 acc = { outputs[0], outputs[1] };
        float accLen = Vector2Length(acc);
        if (canMove && accLen > 0.0001f){
            float mag = fminf(accLen, 1.0f);
            acc = Vector2Scale(Vector2Scale(acc, 1.0f/accLen), PREY_BRAIN_ACCEL * mag);
        } else {
            acc = (Vector2){0,0};
        }

        pr->brainInputCount = PREY_BRAIN_INPUTS;
        for (int bi=0; bi<PREY_BRAIN_INPUTS; bi++) pr->brainInputs[bi] = inputs[bi];
        pr->brainRawOutput = (Vector2){ outputs[0], outputs[1] };
        pr->brainAccel = acc;

        if (canMove){
            pr->vel = Vector2Add(pr->vel, Vector2Scale(acc, dt));
            pr->vel = Vector2Scale(pr->vel, PREY_FRICTION);
            LimitVelocity(&pr->vel, pr->maxSpeed);
        } else {
            pr->vel = Vector2Scale(pr->vel, 0.85f); // slow stop when starved
        }
        pr->pos = Vector2Add(pr->pos, Vector2Scale(pr->vel, dt));
        BounceOffWalls(&pr->pos, &pr->vel, pr->radius);

        float speed = Vector2Length(pr->vel);
        if (speed < PREY_SLOW_SPEED) pr->energy += pr->restGain * PREY_REST_REGEN_FACTOR * dt;
        pr->energy -= pr->baseMetab * dt;
        if (canMove) pr->energy -= pr->moveCost * speed * dt;
        if (pr->energy < 0.0f) pr->energy = 0.0f; // floor at 0 — death only by being eaten

        // Time-based reproduction (survive PREY_REPRO_AGE seconds)
        pr->reproCooldown -= dt; if (pr->reproCooldown<0) pr->reproCooldown=0;
        if (pr->age >= PREY_REPRO_AGE && pr->reproCooldown<=0 && PREY.count < MAX_PREY){
            float childEnergy = pr->energy * PREY_SPLIT_FRACTION;
            Prey child;
            MutatePreyFromParent(pr, &child);
            child.pos = Vector2Add(pr->pos, (Vector2){ frand_range(-10,10), frand_range(-10,10) });
            child.pos.x = Clamp(child.pos.x, WORLD.x+child.radius, WORLD.x+WORLD.width-child.radius);
            child.pos.y = Clamp(child.pos.y, WORLD.y+child.radius, WORLD.y+WORLD.height-child.radius);
            child.energy = childEnergy;
            if (PreyPush(&PREY, child) >= 0){
                pr->energy -= childEnergy;
                pr->reproCooldown = PREY_REPRO_COOLDOWN;
                pr->children++;
            }
        }
    }
    BuildPreyGrid(); // post-move for predators & collisions
}

// ------------------------ Update: Predators --------------------------------
static void UpdatePredators(float dt){
    static int nearbyPrey2[256], nearbyPred2[64];

    for (int i=0;i<PRED.count;i++){
        Predator* pd = &PRED.data[i];
        if (!pd->alive) continue;
        pd->age += dt;
        pd->timeSinceMeal += dt;
        pd->lastMealEnergy *= 0.995f;
        if (pd->digestionTimer > 0.0f) pd->digestionTimer -= dt;

        // Facing direction from velocity
        float heading = 0.0f;
        float spd = Vector2Length(pd->vel);
        if (spd > 1.0f) heading = atan2f(pd->vel.y, pd->vel.x);

        float fovRad = PRED_RAY_FOV_DEG * DEG2RAD;
        int npCnt  = GatherPreyInRadius(pd->pos, PRED_RAY_RANGE, nearbyPrey2, 256, -1);
        int npdCnt = GatherPredInRadius(pd->pos, PRED_RAY_RANGE, nearbyPred2, 64, i);

        // Build inputs: PRED_RAY_COUNT rays × 2 values + energy
        float inputs[PRED_BRAIN_INPUTS];
        int in = 0;
        for (int r=0; r<PRED_RAY_COUNT; r++){
            float angle = heading - fovRad*0.5f + fovRad*(float)r/(float)(PRED_RAY_COUNT-1);
            Vector2 dir = { cosf(angle), sinf(angle) };
            inputs[in++] = RaycastCircles(pd->pos, dir, PRED_RAY_RANGE, nearbyPrey2, npCnt, preyPos, preyRad);
            inputs[in++] = RaycastCircles(pd->pos, dir, PRED_RAY_RANGE, nearbyPred2, npdCnt, predPos, predRad);
        }
        inputs[in++] = SignedFromValue(pd->energy, PRED_REPRO_THRESHOLD * 1.1f);

        float outputs[BRAIN_OUTPUTS];
        BrainEvaluate(&pd->brain, inputs, outputs);

        Vector2 acc = { outputs[0], outputs[1] };
        float accLen = Vector2Length(acc);
        if (accLen > 0.0001f){
            float mag = fminf(accLen, 1.0f);
            acc = Vector2Scale(Vector2Scale(acc, 1.0f/accLen), PRED_BRAIN_ACCEL * mag);
        } else {
            acc = (Vector2){0,0};
        }

        pd->brainInputCount = PRED_BRAIN_INPUTS;
        for (int bi=0; bi<PRED_BRAIN_INPUTS; bi++) pd->brainInputs[bi] = inputs[bi];
        pd->brainRawOutput = (Vector2){ outputs[0], outputs[1] };
        pd->brainAccel = acc;

        pd->vel = Vector2Add(pd->vel, Vector2Scale(acc, dt));
        pd->vel = Vector2Scale(pd->vel, PRED_FRICTION);
        LimitVelocity(&pd->vel, pd->maxSpeed);
        pd->pos = Vector2Add(pd->pos, Vector2Scale(pd->vel, dt));
        BounceOffWalls(&pd->pos, &pd->vel, pd->radius);

        float speed=Vector2Length(pd->vel);
        pd->energy -= pd->baseMetab * dt;
        pd->energy -= pd->moveCost * speed * dt;
        if (pd->energy <= 0.0f){ pd->alive=false; continue; }

        // Eat prey — digestion cooldown: eating during it kills the prey but gives no energy
        int ex0,ey0,ex1,ey1; float eatQuery = MAX_RADIUS*2.2f;
        CellRangeForCircle(pd->pos, eatQuery, &ex0,&ey0,&ex1,&ey1);
        bool ate=false;
        for (int cy=ey0; cy<=ey1 && !ate; cy++){
            for (int cx=ex0; cx<=ex1 && !ate; cx++){
                int cid=cy*GRID_COLS+cx; int start=cellStarts[cid], count=cellCounts[cid];
                for (int k=0;k<count;k++){
                    int j=preyIndices[start+k]; if (!PREY.data[j].alive) continue;
                    float eatR = pd->radius + PREY.data[j].radius;
                    if (Vector2DistanceSqr(pd->pos, PREY.data[j].pos) <= eatR*eatR){
                        PREY.data[j].alive=false;
                        pd->eaten++;
                        if (pd->digestionTimer <= 0.0f){
                            float meal = fmaxf(PREY.data[j].energy * pd->extractCoeff, MIN_MEAL_GAIN);
                            pd->energy += meal;
                            pd->lastMealEnergy = meal;
                            pd->timeSinceMeal = 0.0f;
                            pd->digestionTimer = PRED_DIGESTION_TIME;
                        }
                        ate=true; break;
                    }
                }
            }
        }

        // Reproduction
        pd->reproCooldown -= dt; if (pd->reproCooldown<0) pd->reproCooldown=0;
        if (pd->energy >= PRED_REPRO_THRESHOLD && pd->reproCooldown<=0 && PRED.count < MAX_PRED){
            float childEnergy = pd->energy * PRED_SPLIT_FRACTION;
            Predator child;
            MutatePredFromParent(pd, &child);
            child.pos = Vector2Add(pd->pos, (Vector2){ frand_range(-12,12), frand_range(-12,12) });
            child.pos.x=Clamp(child.pos.x, WORLD.x+child.radius, WORLD.x+WORLD.width-child.radius);
            child.pos.y=Clamp(child.pos.y, WORLD.y+child.radius, WORLD.y+WORLD.height-child.radius);
            child.energy = childEnergy;
            if (PredPush(&PRED, child) >= 0){
                pd->energy -= childEnergy;
                pd->reproCooldown = PRED_REPRO_COOLDOWN;
                pd->children++;
            }
        }
    }
}

// ------------------------------ Collisions --------------------------------
static void ResolvePreyCollisions(void){
    float queryR = MAX_RADIUS*2.0f;
    BuildPreyGrid();
    for (int iter=0; iter<COLLISION_ITERATIONS; iter++){
        if (iter>0) BuildPreyGrid();
        for (int i=0;i<PREY.count;i++){
            if (!PREY.data[i].alive) continue;
            Prey* a=&PREY.data[i];

            int cx0,cy0,cx1,cy1; CellRangeForCircle(a->pos, queryR, &cx0,&cy0,&cx1,&cy1);
            for (int cy=cy0; cy<=cy1; cy++){
                for (int cx=cx0; cx<=cx1; cx++){
                    int cid=cy*GRID_COLS+cx; int start=cellStarts[cid], count=cellCounts[cid];
                    for (int k=0;k<count;k++){
                        int j=preyIndices[start+k]; if (j<=i || !PREY.data[j].alive) continue;
                        Prey* b=&PREY.data[j];
                        float minDist = a->radius + b->radius;
                        Vector2 d=Vector2Subtract(b->pos,a->pos);
                        float d2=Vector2LengthSqr(d); if (d2<0.0001f) d2=0.0001f;
                        if (d2 < minDist*minDist){
                            float dist=sqrtf(d2); Vector2 n=Vector2Scale(d,1.0f/dist);
                            float overlap=minDist-dist;
                            Vector2 push = Vector2Scale(n, overlap*0.5f);
                            a->pos=Vector2Subtract(a->pos, push);
                            b->pos=Vector2Add(b->pos, push);
                            ClampToWorld(&a->pos, a->radius);
                            ClampToWorld(&b->pos, b->radius);
                            Vector2 relv=Vector2Subtract(b->vel,a->vel);
                            float reln=relv.x*n.x+relv.y*n.y;
                            if (reln<0){ float jimp=-reln*0.5f; a->vel=Vector2Subtract(a->vel,Vector2Scale(n,jimp)); b->vel=Vector2Add(b->vel,Vector2Scale(n,jimp)); }
                        }
                    }
                }
            }
        }
    }
}
static void ResolvePredCollisions(void){
    float queryR = MAX_RADIUS*2.0f;
    BuildPredGrid();
    for (int iter=0; iter<COLLISION_ITERATIONS; iter++){
        if (iter>0) BuildPredGrid();
        for (int i=0;i<PRED.count;i++){
            if (!PRED.data[i].alive) continue;
            Predator* a=&PRED.data[i];
            int cx0,cy0,cx1,cy1; CellRangeForCircle(a->pos, queryR, &cx0,&cy0,&cx1,&cy1);
            for (int cy=cy0; cy<=cy1; cy++){
                for (int cx=cx0; cx<=cx1; cx++){
                    int cid=cy*GRID_COLS+cx; int start=predCellStarts[cid], count=predCellCounts[cid];
                    for (int k=0;k<count;k++){
                        int j=predIndices[start+k]; if (j<=i || !PRED.data[j].alive) continue;
                        Predator* b=&PRED.data[j];
                        float minDist = a->radius + b->radius;
                        Vector2 d=Vector2Subtract(b->pos,a->pos);
                        float d2=Vector2LengthSqr(d); if (d2<0.0001f) d2=0.0001f;
                        if (d2<minDist*minDist){
                            float dist=sqrtf(d2); Vector2 n=Vector2Scale(d,1.0f/dist);
                            float overlap=minDist-dist;
                            Vector2 push = Vector2Scale(n, overlap*0.5f);
                            a->pos=Vector2Subtract(a->pos, push);
                            b->pos=Vector2Add(b->pos, push);
                            ClampToWorld(&a->pos, a->radius);
                            ClampToWorld(&b->pos, b->radius);
                            Vector2 relv=Vector2Subtract(b->vel,a->vel);
                            float reln=relv.x*n.x+relv.y*n.y;
                            if (reln<0){ float jimp=-reln*0.5f; a->vel=Vector2Subtract(a->vel,Vector2Scale(n,jimp)); b->vel=Vector2Add(b->vel,Vector2Scale(n,jimp)); }
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------ Selection ---------------------------------
typedef enum { SEL_NONE=0, SEL_PREY=1, SEL_PRED=2 } SelType;
typedef struct { SelType type; int id; } Selection;
static Selection SELECTED = { SEL_NONE, 0 };

static int FindPreyIndexByID(int id){ for (int i=0;i<PREY.count;i++) if (PREY.data[i].alive && PREY.data[i].id==id) return i; return -1; }
static int FindPredIndexByID(int id){ for (int i=0;i<PRED.count;i++) if (PRED.data[i].alive && PRED.data[i].id==id) return i; return -1; }
static void ClearSelection(void){ SELECTED.type=SEL_NONE; SELECTED.id=0; }

static void SelectAtWorldPoint(Vector2 wp){
    int bestType=0, bestID=0; float bestD2=1e20f;
    for (int i=0;i<PREY.count;i++){ if (!PREY.data[i].alive) continue; float r=PREY.data[i].radius*1.4f;
        float d2=Vector2DistanceSqr(wp,PREY.data[i].pos); if (d2<r*r && d2<bestD2){ bestD2=d2; bestType=SEL_PREY; bestID=PREY.data[i].id; } }
    for (int i=0;i<PRED.count;i++){ if (!PRED.data[i].alive) continue; float r=PRED.data[i].radius*1.4f;
        float d2=Vector2DistanceSqr(wp,PRED.data[i].pos); if (d2<r*r && d2<bestD2){ bestD2=d2; bestType=SEL_PRED; bestID=PRED.data[i].id; } }
    if (bestType){ SELECTED.type=(SelType)bestType; SELECTED.id=bestID; } else ClearSelection();
}

// ------------------- Draw rays for selected entity (world space) -----------
static void DrawSelectionRays(void){
    if (SELECTED.type == SEL_NONE) return;

    Vector2 pos = {0};
    float heading = 0.0f;
    float fovRad;
    int rayCount;
    float rayRange;
    float brainInputsCopy[BRAIN_MAX_INPUTS];
    int bic = 0;

    if (SELECTED.type == SEL_PREY){
        int idx = FindPreyIndexByID(SELECTED.id); if (idx < 0) return;
        Prey* e = &PREY.data[idx];
        pos = e->pos;
        float spd = Vector2Length(e->vel);
        if (spd > 1.0f) heading = atan2f(e->vel.y, e->vel.x);
        fovRad   = PREY_RAY_FOV_DEG * DEG2RAD;
        rayCount = PREY_RAY_COUNT; rayRange = PREY_RAY_RANGE;
        bic = e->brainInputCount;
        memcpy(brainInputsCopy, e->brainInputs, sizeof(float)*bic);
    } else {
        int idx = FindPredIndexByID(SELECTED.id); if (idx < 0) return;
        Predator* e = &PRED.data[idx];
        pos = e->pos;
        float spd = Vector2Length(e->vel);
        if (spd > 1.0f) heading = atan2f(e->vel.y, e->vel.x);
        fovRad   = PRED_RAY_FOV_DEG * DEG2RAD;
        rayCount = PRED_RAY_COUNT; rayRange = PRED_RAY_RANGE;
        bic = e->brainInputCount;
        memcpy(brainInputsCopy, e->brainInputs, sizeof(float)*bic);
    }

    float halfFov = fovRad * 0.5f;

    for (int r = 0; r < rayCount; r++){
        float angle = heading - halfFov + fovRad*(float)r/(float)(rayCount-1);
        Vector2 dir = { cosf(angle), sinf(angle) };

        float hitPrey = (r*2+0 < bic) ? brainInputsCopy[r*2+0] : 0.0f;
        float hitPred = (r*2+1 < bic) ? brainInputsCopy[r*2+1] : 0.0f;

        // hitX encodes 1 - dist/rayRange, so actual dist = (1-hitX)*rayRange
        float hitDist = rayRange;
        Color lineCol = (Color){220, 220, 220, 160};
        Color dotCol  = BLACK;
        bool showDot  = false;

        if (hitPred > 0.001f){
            hitDist = (1.0f - hitPred) * rayRange;
            lineCol = (Color){255, 60, 60, 255};
            dotCol  = (Color){255, 40, 40, 255};
            showDot = true;
        } else if (hitPrey > 0.001f){
            hitDist = (1.0f - hitPrey) * rayRange;
            lineCol = (Color){60, 255, 100, 255};
            dotCol  = (Color){40, 255, 80, 255};
            showDot = true;
        }

        Vector2 end = { pos.x + dir.x * hitDist, pos.y + dir.y * hitDist };
        DrawLineEx(pos, end, 2.0f, lineCol);
        if (showDot) DrawCircleV(end, 5.5f, dotCol);
    }
}

// --------------------------- CSV Logging -----------------------------------
static FILE* csvLog = NULL;
static double csvSimTime = 0.0;
static char csvLogPath[1024] = {0};

static void CsvOpen(void){
    char exePath[1024] = {0};
    uint32_t size = sizeof(exePath);
    char logDir[1024] = {0};
    if (_NSGetExecutablePath(exePath, &size) == 0){
        char *dir = dirname(exePath);
        snprintf(logDir, sizeof(logDir), "%s/logs", dir);
    } else {
        snprintf(logDir, sizeof(logDir), "logs");
    }
    mkdir(logDir, 0755);

    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char stamp[64];
    strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", t);
    snprintf(csvLogPath, sizeof(csvLogPath), "%s/run_%s.csv", logDir, stamp);

    csvLog = fopen(csvLogPath, "w");
    if (!csvLog) return;
    fprintf(csvLog, "time_s,prey,pred,"
                    "avg_spd_prey,avg_spd_pred,"
                    "avg_rad_prey,avg_rad_pred,"
                    "avg_met_prey,avg_met_pred\n");
    fflush(csvLog);
}

static void CsvWriteRow(int nPrey, int nPred,
                        float spdPrey, float spdPred,
                        float radPrey, float radPred,
                        float metPrey, float metPred,
                        float unused0, float unused1){
    (void)unused0; (void)unused1;
    if (!csvLog) return;
    fprintf(csvLog, "%.1f,%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%.3f\n",
            csvSimTime, nPrey, nPred,
            spdPrey, spdPred, radPrey, radPred,
            metPrey, metPred);
    fflush(csvLog);
}

// --------------------------- Sampling & Charts -----------------------------
static int  smpCount=0, smpStart=0; static float smpAccum=0.0f;

// Auto-spawn timer
#define AUTOSPAWN_INTERVAL  10.0f
#define AUTOSPAWN_PREY      3
#define AUTOSPAWN_PRED      1
static float autoSpawnAccum = 0.0f;
static int   smpPopPrey[SAMPLE_CAP], smpPopPred[SAMPLE_CAP];
static float smpSpdPrey[SAMPLE_CAP], smpSpdPred[SAMPLE_CAP];
static float smpRadPrey[SAMPLE_CAP], smpRadPred[SAMPLE_CAP];
static float smpMetPrey[SAMPLE_CAP], smpMetPred[SAMPLE_CAP];

static void PushSample(void){
    int idx;
    if (smpCount < SAMPLE_CAP){ idx = (smpStart + smpCount) % SAMPLE_CAP; smpCount++; }
    else { idx = smpStart; smpStart = (smpStart + 1) % SAMPLE_CAP; }

    smpPopPrey[idx] = PREY.count;
    smpPopPred[idx] = PRED.count;

    double sumSpdPrey=0, sumRadPrey=0, sumMetPrey=0; int nPrey=0;
    for (int i=0;i<PREY.count;i++){
        if (!PREY.data[i].alive) continue; nPrey++;
        sumSpdPrey += PREY.data[i].maxSpeed;
        sumRadPrey += PREY.data[i].radius;
        sumMetPrey += PREY.data[i].baseMetab;
    }
    double sumSpdPred=0, sumRadPred=0, sumMetPred=0; int nPred=0;
    for (int i=0;i<PRED.count;i++){
        if (!PRED.data[i].alive) continue; nPred++;
        sumSpdPred += PRED.data[i].maxSpeed;
        sumRadPred += PRED.data[i].radius;
        sumMetPred += PRED.data[i].baseMetab;
    }
    smpSpdPrey[idx]  = (nPrey>0) ? (float)(sumSpdPrey/nPrey) : 0.0f;
    smpSpdPred[idx]  = (nPred>0) ? (float)(sumSpdPred/nPred) : 0.0f;
    smpRadPrey[idx]  = (nPrey>0) ? (float)(sumRadPrey/nPrey) : 0.0f;
    smpRadPred[idx]  = (nPred>0) ? (float)(sumRadPred/nPred) : 0.0f;
    smpMetPrey[idx]  = (nPrey>0) ? (float)(sumMetPrey/nPrey) : 0.0f;
    smpMetPred[idx]  = (nPred>0) ? (float)(sumMetPred/nPred) : 0.0f;

    // Write to CSV
    CsvWriteRow(PREY.count, PRED.count,
                smpSpdPrey[idx], smpSpdPred[idx],
                smpRadPrey[idx], smpRadPred[idx],
                smpMetPrey[idx], smpMetPred[idx],
                0.0f, 0.0f);
}

static void DrawTrend2(Rectangle rect, const char* title,
                       const float* serieA, const float* serieB,
                       bool ints, bool showGrid){
    DrawRectangleRec(rect, Fade(BLACK, 0.35f));
    DrawRectangleLinesEx(rect, 1.5f, (Color){220,220,220,200});
    DrawText(title, (int)rect.x + 10, (int)rect.y + 8, 18, RAYWHITE);

    if (smpCount < 2) return;

    float minV = 1e9f, maxV = -1e9f;
    for (int i=0;i<smpCount;i++){
        int idx=(smpStart+i)%SAMPLE_CAP;
        float a = serieA[idx], b = serieB[idx];
        if (a<minV) minV=a; if (a>maxV) maxV=a;
        if (b<minV) minV=b; if (b>maxV) maxV=b;
    }
    if (maxV <= minV) { maxV = minV + 1.0f; }
    float pad = (maxV - minV) * 0.08f; if (pad < 0.001f) pad = 0.001f;
    float vMin = minV - pad, vMax = maxV + pad;

    float left=rect.x+10, right=rect.x+rect.width-10;
    float top=rect.y+28, bottom=rect.y+rect.height-10;

    if (showGrid){
        int gridN=4;
        for (int g=0; g<=gridN; g++){
            float t=(float)g/(float)gridN;
            float y=bottom - t*(bottom-top);
            DrawLineEx((Vector2){left,y}, (Vector2){right,y}, 1.0f, (Color){200,200,200,70});
            float label = vMin + t*(vMax-vMin);
            if (ints) DrawText(TextFormat("%d", (int)roundf(label)), (int)right-36, (int)y-8, 14, (Color){230,230,230,180});
            else      DrawText(TextFormat("%.1f", label),            (int)right-50, (int)y-8, 14, (Color){230,230,230,180});
        }
    }

    int n=smpCount; float w=right-left, h=bottom-top;
    Vector2 prevA={0}, prevB={0};
    for (int i=0;i<n;i++){
        int idx=(smpStart+i)%SAMPLE_CAP;
        float x=left + (n>1? (w*(float)i/(float)(n-1)) : 0);
        float yA=bottom - (h*(serieA[idx]-vMin)/(vMax-vMin));
        float yB=bottom - (h*(serieB[idx]-vMin)/(vMax-vMin));
        Vector2 pA={x,yA}, pB={x,yB};
        if (i>0){ DrawLineEx(prevA,pA, 2.0f, GREEN); DrawLineEx(prevB,pB, 2.0f, RED); }
        prevA=pA; prevB=pB;
    }
}

static void DrawPopulationChart(Rectangle rect){
    DrawRectangleRec(rect, Fade(BLACK, 0.45f));
    DrawRectangleLinesEx(rect, 2, (Color){220,220,220,200});
    DrawText("Population", (int)rect.x+10, (int)rect.y+8, 18, RAYWHITE);

    if (smpCount < 2) return;

    int maxVal = 1;
    for (int i=0;i<smpCount;i++){
        int idx=(smpStart+i)%SAMPLE_CAP;
        if (smpPopPrey[idx] > maxVal) maxVal = smpPopPrey[idx];
        if (smpPopPred[idx] > maxVal) maxVal = smpPopPred[idx];
    }

    float left=rect.x+10, right=rect.x+rect.width-10;
    float top=rect.y+28, bottom=rect.y+rect.height-24;

    int gridN=4;
    for (int g=0; g<=gridN; g++){
        float t=(float)g/(float)gridN;
        float y=bottom - t*(bottom-top);
        DrawLineEx((Vector2){left,y}, (Vector2){right,y}, 1.0f, (Color){200,200,200,70});
        int label = (int)(t * maxVal + 0.5f);
        DrawText(TextFormat("%d", label), (int)right - 36, (int)y - 8, 14, (Color){230,230,230,180});
    }

    int n=smpCount; float w=right-left, h=bottom-top;
    Vector2 prevPrey={0}, prevPred={0};
    for (int i=0;i<n;i++){
        int idx=(smpStart+i)%SAMPLE_CAP;
        float x=left + (n>1 ? (w*(float)i/(float)(n-1)) : 0);
        float yPrey=bottom - (h*(float)smpPopPrey[idx]/(float)maxVal);
        float yPred=bottom - (h*(float)smpPopPred[idx]/(float)maxVal);
        Vector2 pPrey={x,yPrey}, pPred={x,yPred};
        if (i>0){ DrawLineEx(prevPrey,pPrey, 2.0f, GREEN); DrawLineEx(prevPred,pPred, 2.0f, RED); }
        prevPrey=pPrey; prevPred=pPred;
    }
}

static void DrawPopulationLegend(Rectangle chartRect){
    float y = chartRect.y + chartRect.height + 8.0f;
    float x = chartRect.x + 8.0f;
    DrawRectangle((int)x, (int)y, 10, 10, GREEN); DrawText("Prey", (int)x+14, (int)y-2, 16, RAYWHITE);
    DrawRectangle((int)x+74, (int)y, 10, 10, RED); DrawText("Pred", (int)x+90, (int)y-2, 16, RAYWHITE);
}

// ------------------------------ Drawing -----------------------------------
static void DrawWorld(void){
    Color shadow=(Color){0,0,0,30};
    Rectangle sh=WORLD; sh.x+=6; sh.y+=6; DrawRectangleRec(sh, shadow);
    DrawRectangleRec(WORLD, (Color){50,50,50,255});
    DrawRectangleLinesEx(WORLD, WORLD_BORDER_PX, (Color){110,110,110,255});
}
static void DrawEntities(void){
    for (int i=0;i<PREY.count;i++){
        if (!PREY.data[i].alive) continue;
        Vector2 p=PREY.data[i].pos; float r=PREY.data[i].radius;
        DrawCircleV(p, r, GREEN);
        DrawCircleLines((int)p.x, (int)p.y, r, (Color){20,60,20,210});
    }
    for (int i=0;i<PRED.count;i++){
        if (!PRED.data[i].alive) continue;
        Vector2 p=PRED.data[i].pos; float r=PRED.data[i].radius;
        DrawCircleV(p, r, RED);
        DrawCircleLines((int)p.x, (int)p.y, r, (Color){100,10,10,220});
    }
}

static void DrawStatsPanel(void){
    const int FS_TITLE = 22;
    const int FS = 18;
    const int FS_SMALL = 16;

    int sw=GetScreenWidth(), sh=GetScreenHeight(), panelW=320;
    Rectangle panel={ (float)(sw - panelW - 12), 12.0f, (float)panelW, (float)sh - 24.0f };

    if (SELECTED.type==SEL_PREY){ if (FindPreyIndexByID(SELECTED.id)<0){ ClearSelection(); return; } }
    else if (SELECTED.type==SEL_PRED){ if (FindPredIndexByID(SELECTED.id)<0){ ClearSelection(); return; } }
    else return;

    DrawRectangleRec(panel, Fade(BLACK, 0.45f));
    DrawRectangleLinesEx(panel, 2, (Color){220,220,220,200});

    int x=(int)panel.x+12, y=(int)panel.y+12;

    if (SELECTED.type==SEL_PREY){
        int idx=FindPreyIndexByID(SELECTED.id); Prey *e=&PREY.data[idx];
        DrawText("Selected: Prey", x,y,FS_TITLE,RAYWHITE); y+=FS_TITLE+4;
        DrawText(TextFormat("Gen %d  ID %d", e->generation, e->id), x,y,FS,RAYWHITE); y+=FS+2;
        DrawText(TextFormat("Energy: %.1f", e->energy), x,y,FS,RAYWHITE); y+=FS+2;
        DrawText(TextFormat("Speed cur: %.0f", Vector2Length(e->vel)), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Speed max: %.0f", e->maxSpeed), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+6;
        DrawText(TextFormat("Radius: %.1f", e->radius), x,y,FS,RAYWHITE); y+=FS+2;
        DrawText(TextFormat("Age: %.1fs  Kids: %d", e->age, e->children), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Repro CD (s): %.1f", e->reproCooldown), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+8;

        // Genes sub-box (short labels to avoid overflow)
        Rectangle genes = { panel.x+8, (float)y, panel.width-16, 156 };
        DrawRectangleRec(genes, Fade(BLACK, 0.35f));
        DrawRectangleLinesEx(genes, 1.5f, (Color){220,220,220,200});
        int gx = (int)genes.x + 10, gy = (int)genes.y + 8;
        DrawText("Genes", gx, gy, FS, RAYWHITE); gy += FS+4;
        DrawText(TextFormat("maxSpeed: %.0f", e->maxSpeed), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("radius: %.1f", e->radius), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("baseMetab: %.2f", e->baseMetab), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("moveCost: %.3f", e->moveCost), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("restGain: %.2f", e->restGain), gx, gy, FS_SMALL, RAYWHITE);

        float brainY = genes.y + genes.height + 12.0f;
        float brainHeight = panel.y + panel.height - 32.0f - brainY; // fill to bottom of panel
        const char* preyLabels[PREY_BRAIN_INPUTS];
        static char preyLabelBuf[PREY_BRAIN_INPUTS][16];
        for (int r=0;r<PREY_RAY_COUNT;r++){
            snprintf(preyLabelBuf[r*2+0], 16, "r%d_prey", r);
            snprintf(preyLabelBuf[r*2+1], 16, "r%d_pred", r);
            preyLabels[r*2+0] = preyLabelBuf[r*2+0];
            preyLabels[r*2+1] = preyLabelBuf[r*2+1];
        }
        preyLabels[PREY_RAY_COUNT*2] = "energy";
        Rectangle brainBox = { panel.x+8, brainY, panel.width-16, brainHeight };
        DrawBrainInspector(brainBox,
                           preyLabels, PREY_BRAIN_INPUTS,
                           e->brainInputs, e->brainInputCount,
                           e->brainRawOutput, e->brainAccel,
                           PREY_BRAIN_ACCEL,
                           FS, FS_SMALL);
    } else {
        int idx=FindPredIndexByID(SELECTED.id); Predator *e=&PRED.data[idx];
        DrawText("Selected: Predator", x,y,FS_TITLE,RAYWHITE); y+=FS_TITLE+4;
        DrawText(TextFormat("Gen %d  ID %d", e->generation, e->id), x,y,FS,RAYWHITE); y+=FS+2;
        DrawText(TextFormat("Energy: %.1f", e->energy), x,y,FS,RAYWHITE); y+=FS+2;
        DrawText(TextFormat("Last meal: +%.1f", e->lastMealEnergy), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Time since meal: %.1fs", e->timeSinceMeal), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Digestion CD: %.2fs", e->digestionTimer>0?e->digestionTimer:0.0f), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Speed cur: %.0f", Vector2Length(e->vel)), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Speed max: %.0f", e->maxSpeed), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+6;
        DrawText(TextFormat("Radius: %.1f", e->radius), x,y,FS,RAYWHITE); y+=FS+2;
        DrawText(TextFormat("Age: %.1fs  Eaten: %d", e->age, e->eaten), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+2;
        DrawText(TextFormat("Kids: %d  Repro CD (s): %.1f", e->children, e->reproCooldown), x,y,FS_SMALL,RAYWHITE); y+=FS_SMALL+8;

        Rectangle genes = { panel.x+8, (float)y, panel.width-16, 176 };
        DrawRectangleRec(genes, Fade(BLACK, 0.35f));
        DrawRectangleLinesEx(genes, 1.5f, (Color){220,220,220,200});
        int gx = (int)genes.x + 10, gy = (int)genes.y + 8;
        DrawText("Genes", gx, gy, FS, RAYWHITE); gy += FS+4;
        DrawText(TextFormat("maxSpeed: %.0f", e->maxSpeed), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("radius: %.1f", e->radius), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("baseMetab: %.2f", e->baseMetab), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("moveCost: %.3f", e->moveCost), gx, gy, FS_SMALL, RAYWHITE); gy += FS_SMALL+2;
        DrawText(TextFormat("extractCoeff: %.2f", e->extractCoeff), gx, gy, FS_SMALL, RAYWHITE);

        float brainY = genes.y + genes.height + 12.0f;
        float brainHeight = panel.y + panel.height - 32.0f - brainY;
        const char* predLabels[PRED_BRAIN_INPUTS];
        static char predLabelBuf[PRED_BRAIN_INPUTS][16];
        for (int r=0;r<PRED_RAY_COUNT;r++){
            snprintf(predLabelBuf[r*2+0], 16, "r%d_prey", r);
            snprintf(predLabelBuf[r*2+1], 16, "r%d_pred", r);
            predLabels[r*2+0] = predLabelBuf[r*2+0];
            predLabels[r*2+1] = predLabelBuf[r*2+1];
        }
        predLabels[PRED_RAY_COUNT*2] = "energy";
        Rectangle brainBox = { panel.x+8, brainY, panel.width-16, brainHeight };
        DrawBrainInspector(brainBox,
                           predLabels, PRED_BRAIN_INPUTS,
                           e->brainInputs, e->brainInputCount,
                           e->brainRawOutput, e->brainAccel,
                           PRED_BRAIN_ACCEL,
                           FS, FS_SMALL);
    }
    // footer tip
    DrawText("Tip: click empty space to clear", x, (int)(panel.y + panel.height - 26), 16, (Color){220,220,220,220});
}

// ------------------------------- Main -------------------------------------
int main(void){
    srand((unsigned)time(NULL));
    SetConfigFlags(FLAG_MSAA_4X_HINT);
    InitWindow(SCREEN_W, SCREEN_H, "Predator vs Prey — raylib");
    SetTargetFPS(120);

    Camera2D cam={0};
    cam.target=(Vector2){ WORLD.x + WORLD.width/2.0f, WORLD.y + WORLD.height/2.0f };
    cam.offset=(Vector2){ SCREEN_W/2.0f, SCREEN_H/2.0f };
    cam.zoom=0.85f;

    PreyVecInit(&PREY,1024); PredVecInit(&PRED,128);

    InitPopulation();

    // Grid buffers
    GRID_COLS=(int)ceilf(WORLD.width/CELL_SIZE);
    GRID_ROWS=(int)ceilf(WORLD.height/CELL_SIZE);
    GRID_CELLS=GRID_COLS*GRID_ROWS;
    cellCounts=(int*)malloc(sizeof(int)*GRID_CELLS);
    cellStarts=(int*)malloc(sizeof(int)*GRID_CELLS);
    cellWrite =(int*)malloc(sizeof(int)*GRID_CELLS);
    preyIndicesCap=PREY.count+64; preyIndices=(int*)malloc(sizeof(int)*preyIndicesCap);

    predCellCounts=(int*)malloc(sizeof(int)*GRID_CELLS);
    predCellStarts=(int*)malloc(sizeof(int)*GRID_CELLS);
    predCellWrite =(int*)malloc(sizeof(int)*GRID_CELLS);
    predIndicesCap=PRED.count+32; predIndices=(int*)malloc(sizeof(int)*predIndicesCap);

    CsvOpen();

    bool paused=false;
    Vector2 leftDownPos={0}; const float CLICK_SLOP=5.0f;

    // Charts dock (WORLD-anchored) — OUTSIDE world, at top-right
    const float dockMargin=16.0f;
    const float popW=420.0f, popH=200.0f;
    const float miniH=130.0f, miniGap=10.0f;
    const float dockPad=10.0f;
    const int   miniCount=3; // Speed, Size, Metabolism
    const float legendH=24.0f;

    // Seed initial sample
    PushSample();

    while (!WindowShouldClose()){
        float dt=GetFrameTime();
        if (!paused) csvSimTime += dt;

        // Brain box scroll: consume wheel when mouse is over the stats panel
        {
            int sw2=GetScreenWidth(), panelW2=320;
            Vector2 mp=GetMousePosition();
            bool overPanel = (SELECTED.type!=SEL_NONE) && (mp.x >= sw2 - panelW2 - 12);
            if (overPanel){
                float wh = GetMouseWheelMove();
                if (wh != 0.0f){ brainScrollY -= wh * 22.0f; if (brainScrollY<0) brainScrollY=0; }
            }
        }
        // Reset scroll when selection changes
        static int lastSelID = 0;
        if (SELECTED.id != lastSelID){ brainScrollY=0; lastSelID=SELECTED.id; }

        // Camera: zoom and pan (skip zoom if mouse is over stats panel)
        float wheel=GetMouseWheelMove();
        {
            int sw2=GetScreenWidth(), panelW2=320;
            Vector2 mp=GetMousePosition();
            bool overPanel2 = (SELECTED.type!=SEL_NONE) && (mp.x >= sw2 - panelW2 - 12);
            if (wheel!=0.0f && !overPanel2){
                Vector2 mouse=GetMousePosition();
                Vector2 before=GetScreenToWorld2D(mouse, cam);
                cam.zoom*= (1.0f + wheel*ZOOM_STEP);
                cam.zoom=Clamp(cam.zoom, ZOOM_MIN, ZOOM_MAX);
                Vector2 after=GetScreenToWorld2D(mouse, cam);
                cam.target=Vector2Add(cam.target, Vector2Subtract(before, after));
            }
        }
        if (IsKeyDown(KEY_EQUAL) || IsKeyDown(KEY_KP_ADD)){
            Vector2 m=GetMousePosition(); Vector2 b=GetScreenToWorld2D(m,cam);
            cam.zoom*= (1.0f + ZOOM_STEP*dt*8.0f); cam.zoom=Clamp(cam.zoom, ZOOM_MIN, ZOOM_MAX);
            Vector2 a=GetScreenToWorld2D(m,cam); cam.target=Vector2Add(cam.target, Vector2Subtract(b,a));
        }
        if (IsKeyDown(KEY_MINUS) || IsKeyDown(KEY_KP_SUBTRACT)){
            Vector2 m=GetMousePosition(); Vector2 b=GetScreenToWorld2D(m,cam);
            cam.zoom*= (1.0f - ZOOM_STEP*dt*8.0f); cam.zoom=Clamp(cam.zoom, ZOOM_MIN, ZOOM_MAX);
            Vector2 a=GetScreenToWorld2D(m,cam); cam.target=Vector2Add(cam.target, Vector2Subtract(b,a));
        }
        if (IsMouseButtonPressed(MOUSE_BUTTON_LEFT)){ leftDownPos=GetMousePosition(); }
        if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) || IsMouseButtonDown(MOUSE_BUTTON_MIDDLE)){
            Vector2 d=GetMouseDelta();
            cam.target=Vector2Subtract(cam.target, Vector2Scale(d, 1.0f/cam.zoom));
        }
        if (IsMouseButtonReleased(MOUSE_BUTTON_LEFT)){
            Vector2 releasePos=GetMousePosition();
            float clickDist=Vector2Distance(leftDownPos, releasePos);
            if (clickDist<=CLICK_SLOP){
                int sw=GetScreenWidth(); int panelW=320;
                bool inStatsPanel = (SELECTED.type!=SEL_NONE) && (releasePos.x >= sw - panelW - 12);

                // Charts dock guard
                float dockW = popW + dockPad*2.0f;
                float dockH = dockPad*2.0f + popH + legendH + miniGap
                              + miniCount*(miniH + miniGap) - miniGap;
                Rectangle dock = (Rectangle){
                    WORLD.x + WORLD.width + dockMargin,
                    WORLD.y + dockMargin,
                    dockW, dockH
                };
                Vector2 wp = GetScreenToWorld2D(releasePos, cam);
                bool inDock = CheckCollisionPointRec(wp, dock);

                if (!inStatsPanel && !inDock){
                    if (CheckCollisionPointRec(wp, WORLD)) SelectAtWorldPoint(wp);
                    else ClearSelection();
                }
            }
        }
        float pan=(KEYBOARD_PAN_SPEED*dt)/cam.zoom;
        if (IsKeyDown(KEY_RIGHT)||IsKeyDown(KEY_D)) cam.target.x += pan;
        if (IsKeyDown(KEY_LEFT) ||IsKeyDown(KEY_A)) cam.target.x -= pan;
        if (IsKeyDown(KEY_DOWN) ||IsKeyDown(KEY_S)) cam.target.y += pan;
        if (IsKeyDown(KEY_UP)   ||IsKeyDown(KEY_W)) cam.target.y -= pan;

        if (IsKeyPressed(KEY_R)){ cam.target=(Vector2){ WORLD.x+WORLD.width/2.0f, WORLD.y+WORLD.height/2.0f }; cam.zoom=0.85f; }
        if (IsKeyPressed(KEY_SPACE)){ paused=!paused; }

        // Add entities at mouse
        Vector2 mouseWorld=GetScreenToWorld2D(GetMousePosition(), cam);
        Vector2 clamped={ Clamp(mouseWorld.x, WORLD.x+MIN_RADIUS, WORLD.x+WORLD.width-MIN_RADIUS),
                          Clamp(mouseWorld.y, WORLD.y+MIN_RADIUS, WORLD.y+WORLD.height-MIN_RADIUS) };
        if (IsKeyPressed(KEY_P) && CheckCollisionPointRec(clamped, WORLD) && PREY.count < MAX_PREY) SpawnPreyAt(clamped, START_ENERGY_PREY);
        if (IsKeyPressed(KEY_O) && CheckCollisionPointRec(clamped, WORLD) && PRED.count < MAX_PRED) SpawnPredAt(clamped, START_ENERGY_PRED);

        // Simulation
        if (!paused){
            BuildRaycastArrays();
            UpdatePrey(dt); UpdatePredators(dt);
            ResolvePreyCollisions(); ResolvePredCollisions();
            RemoveDeadCompacting();

            smpAccum += dt;
            while (smpAccum >= SAMPLE_INTERVAL){ PushSample(); smpAccum -= SAMPLE_INTERVAL; }

            autoSpawnAccum += dt;
            if (autoSpawnAccum >= AUTOSPAWN_INTERVAL){
                autoSpawnAccum -= AUTOSPAWN_INTERVAL;
                for (int i = 0; i < AUTOSPAWN_PREY && PREY.count < MAX_PREY; i++){
                    Vector2 p = { frand_range(WORLD.x+30, WORLD.x+WORLD.width-30),
                                  frand_range(WORLD.y+30, WORLD.y+WORLD.height-30) };
                    SpawnPreyAt(p, START_ENERGY_PREY);
                }
                for (int i = 0; i < AUTOSPAWN_PRED && PRED.count < MAX_PRED; i++){
                    Vector2 p = { frand_range(WORLD.x+30, WORLD.x+WORLD.width-30),
                                  frand_range(WORLD.y+30, WORLD.y+WORLD.height-30) };
                    SpawnPredAt(p, START_ENERGY_PRED);
                }
            }
        } else {
            BuildPreyGrid();
        }

        if (SELECTED.type==SEL_PREY && FindPreyIndexByID(SELECTED.id)<0) ClearSelection();
        if (SELECTED.type==SEL_PRED && FindPredIndexByID(SELECTED.id)<0) ClearSelection();

        // Render
        BeginDrawing();
        ClearBackground(LIGHTGRAY);

        BeginMode2D(cam);
        DrawWorld();
        DrawSelectionRays();
        DrawEntities();

        // Charts Dock (outside world, dark box + border)
        float dockW = popW + dockPad*2.0f;
        const float infoH = 64.0f;
        const float infoGap = 12.0f;
        float dockH = dockPad*2.0f + infoH + infoGap + popH + legendH + miniGap
                      + miniCount*(miniH + miniGap) - miniGap;

        Rectangle dock = (Rectangle){
            WORLD.x + WORLD.width + dockMargin,
            WORLD.y + dockMargin,
            dockW, dockH
        };
        DrawRectangleRec(dock, (Color){30,30,30,210});
        DrawRectangleLinesEx(dock, 2, (Color){110,110,110,255});

        float cx = dock.x + dockPad;
        float cy = dock.y + dockPad;

        Rectangle infoRect = { cx, cy, popW, infoH };
        DrawRectangleRec(infoRect, Fade(BLACK, 0.45f));
        DrawRectangleLinesEx(infoRect, 1.5f, (Color){220,220,220,200});
        int infoX = (int)infoRect.x + 12;
        int infoY = (int)infoRect.y + 12;
        DrawText(TextFormat("Prey: %d   Pred: %d", PREY.count, PRED.count), infoX, infoY, 18, RAYWHITE);
        infoY += 22;
        DrawText(TextFormat("FPS: %d   Zoom: %.2fx%s", GetFPS(), cam.zoom, paused?"   [PAUSED]":""), infoX, infoY, 18, RAYWHITE);
        cy += infoH + infoGap;

        Rectangle popRect = { cx, cy, popW, popH };
        DrawPopulationChart(popRect);
        DrawPopulationLegend(popRect);
        cy += popH + legendH + miniGap;

        Rectangle mini = { cx, cy, popW, miniH };
        DrawTrend2(mini, "Avg Speed", smpSpdPrey, smpSpdPred, false, true);
        mini.y += miniH + miniGap;
        DrawTrend2(mini, "Avg Size (radius)", smpRadPrey, smpRadPred, false, true);
        mini.y += miniH + miniGap;
        DrawTrend2(mini, "Avg Metabolism", smpMetPrey, smpMetPred, false, true);

        EndMode2D();

        // selection panel
        DrawStatsPanel();

        EndDrawing();
    }

    PreyVecFree(&PREY); PredVecFree(&PRED);
    free(cellCounts); free(cellStarts); free(cellWrite); free(preyIndices);
    free(predCellCounts); free(predCellStarts); free(predCellWrite); free(predIndices);
    if (csvLog) fclose(csvLog);
    CloseWindow();
    return 0;
}
