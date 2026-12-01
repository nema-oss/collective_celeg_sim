//
// Created by nema on 31/07/26.
//

#ifndef UNTITLED2_PARAMETERS_H
#define UNTITLED2_PARAMETERS_H
#define N_STATES 3
#define WORM_COUNT 32000
#define WIDTH 20//mm
#define HEIGHT 20  //mm
#define GRID_N 200 //dx = WIDTH/GRID_N [mm] = 0.1mm
#define CONSTANT_AREA 0   // 0: baselines A, 1: baselines B
#define N_STEPS 12000
#define TASK "aggregation"
#define CONTROL 0
static const bool DISPERSE = (strcmp(TASK, "dispersal") == 0);
#define BLOCK_SIZE 32
#define SEED 1333
std::string* state_ids = new std::string[N_STATES]{"0", "1", "2"};
#define MAX_ALLOWED_SPEED 0.5f
#define DT 0.33f//0.33
#define PHI_SECRETION_RATE 1.0f // chosen s.t. secretion>evaporation
#define PHI_EVAPORATION_RATE 0.1f //chosen for the half life to be 10s
#define PHI_DIFFUSION_CONSTANT 0.004f // chosen s.t. the typical radius is 0.2mm: d = (0.2mm)^2 * k_evap = 0.004 mm^2/s.
//for phi to admit solution, time and space resolution must respect (missing source)
//D * dt (1/dx^2+1/dy^2) <= 1/2
// 0.004 * 0.33 (200) <=? 1/2
// 0.264 < 1/2
#define SLOWDOWN_FACTOR 0.01f//0.01f
#define MAX_CONCENTRATION 30000000000.0f
#define BOUNDARY_TYPE 0 //or "PERIODIC":0,"WALL":1
#define TRANSITION_TYPE 1 //0: simple L1L2, 1: compound L1L2, -1: constant mean matrix
#define LAMBDA 1.0f //0->dispersal/antisocial, 1->aggregation/social
#define METRIC_TYPE 1 // 0->cluster metric, 1->compound metric
#define ANIMAL_TYPE 0 // 0->worm, 1-> fish
#define FOOD_AMOUNT 0.0f
#define FOOD_CONSUMPTION 0.0055555556f//0.0111111111f//
#define FOOD_PATCH 1
#define FOOD_PATCH_DIAMETER 25
#define ENABLE_DETERMINISTIC_REPLAY 0
#define LOG_EVERY 1
#define INTEGRATION_MODEL 0// 0: input integration (z=phi+food); 1: output integration (z=L(phi)+T(food))
#define LEAN_LOG 0 //if set to 1, saves only positions, neighbor count and food grid.

constexpr const char* EXIT_AGG  = "/state_estimations/best_dphi_compound_metric/l1_aggregation.json";//pareto_front/aggregation/l1_nu_73.70_fc_5.76.json"; //nu_28.86_fc_8.20 nu_73.70_fc_5.76.json
constexpr const char* EXIT_DISP = "/state_estimations/best_dphi_compound_metric/l1_diffusion.json";//pareto_front/dispersal/l1_nu_1.10_fc_9.97.json";
constexpr const char* TRANSITION_PARAMS_AGG  = "/state_estimations/best_dphi_compound_metric/l2_aggregation.json";//"/state_estimations/pareto_front/aggregation/l2_nu_73.70_fc_5.76.json";
constexpr const char* TRANSITION_PARAMS_DISP = "/state_estimations/best_dphi_compound_metric/l2_diffusion.json";//"/state_estimations/pareto_front/dispersal/l2_nu_1.10_fc_9.97.json";


struct SimConfig {
    int   integration_model  = 0;
    float food_amount        = 0.0f;
    float food_consumption   = 0.0f;
};

__constant__ SimConfig c_cfg;


#endif //UNTITLED2_PARAMETERS_H
