#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <random>
#include <algorithm>
#include <map>
#include <iterator>
#include <limits>

using namespace std;

const double G = 1.0;          // Gravitational constant, set to 1 for simplicity, but the real value is 6.67E-11
double dt = 0.001;             // Time step (--dt)
double eps = 0.01;             // Softening parameter (--softening)
const double PI = 3.14159265358979323846;

// Loops over fewer bodies than this run on one thread. Starting a parallel region costs
// tens of microseconds with many threads, which dwarfs the work for a handful of bodies
// (a 2-body orbit ran ~50x slower on 32 threads than on 1).
const int PARALLEL_THRESHOLD = 256;

// Body types. Stars and dark matter only differ in how they are drawn; black holes
// swallow whatever comes within their radius when collisions are set to `sinks`.
enum BodyType { STAR = 0, BLACK_HOLE = 1, DARK_MATTER = 2 };

struct Body {
    int id;                    // Stable ID written to the trajectory (survives merges)
    double mass;               // 0 = massless test particle: feels gravity but exerts none
    double radius;
    double x, y, z;
    double vx, vy, vz;
    double ax, ay, az;
    int type;
};

Body make_body(int id, double mass, double radius,
               double x, double y, double z, double vx, double vy, double vz,
               int type = STAR) {
    Body body = {id, mass, radius, x, y, z, vx, vy, vz, 0.0, 0.0, 0.0, type};
    return body;
}

// Speed of light in simulation units (--light-speed). 0 means black holes pull like any
// other body; otherwise they use the Paczynski-Wiita potential (see black_hole_forces).
double light_speed = 0.0;

bool relativistic_black_hole(const Body& body) {
    return light_speed > 0.0 && body.type == BLACK_HOLE;
}

// Indices of bodies whose gravity is summed by the direct or Barnes-Hut solver. Massless
// test particles (mass 0) are skipped, so e.g. stars orbiting two black holes cost O(N)
// instead of O(N^2). Relativistic black holes are skipped too: black_hole_forces adds
// their pull separately.
vector<int> massive_bodies(const vector<Body>& bodies) {
    vector<int> sources;
    for (int i = 0; i < (int)bodies.size(); i++) {
        if (bodies[i].mass > 0.0 && !relativistic_black_hole(bodies[i])) {
            sources.push_back(i);
        }
    }
    return sources;
}

// Radius of a uniform sphere: mass = density * (4/3) * pi * r^3
double radius_from_density(double mass, double density) {
    return cbrt(3.0 * mass / (4.0 * PI * density));
}

// ---------------------------------------------------------------------------
// Gravity: direct summation, O(N^2)
// ---------------------------------------------------------------------------

void calc_acc_direct(vector<Body>& bodies){

    int N = bodies.size();
    const vector<int> sources = massive_bodies(bodies);
    int S = sources.size();

    //Calculate pairwise accelerations and add them up. Each iteration only writes to body i,
    //so the outer loop can be split across threads without race conditions.
    #pragma omp parallel for schedule(static) if(N >= PARALLEL_THRESHOLD)
    for(int i = 0; i < N; i++){
        double xi = bodies[i].x, yi = bodies[i].y, zi = bodies[i].z;
        double ax = 0.0, ay = 0.0, az = 0.0;

        for(int s = 0; s < S; s++){
            int j = sources[s];
            if(i == j){
                continue;
            }

            double dx = bodies[j].x - xi;
            double dy = bodies[j].y - yi;
            double dz = bodies[j].z - zi;

            double rsquared = dx*dx + dy*dy + dz*dz + eps*eps; //eps^2 added for softening
            //The denominator is (rsquared)^3/2. r*sqrt(r) is much faster than pow(r, 1.5).
            double factor = G * bodies[j].mass / (rsquared * sqrt(rsquared));

            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;
        }

        bodies[i].ax = ax;
        bodies[i].ay = ay;
        bodies[i].az = az;
    }

}

// ---------------------------------------------------------------------------
// Gravity: Barnes-Hut, O(N log N)
// ---------------------------------------------------------------------------
//
// 1. Build an octree: a cube around all bodies is split into 8 smaller cubes, and each
//    cube is split again until every cube holds at most one body.
// 2. Every cube stores its total mass and center of mass (computed bottom-up).
// 3. For each body, walk the tree from the top. If a cube looks small from the body
//    (cube width / distance < theta), its whole contents are treated as one point mass
//    at its center of mass. Otherwise the cube is opened and its 8 children are checked.
//
// theta = 0 opens every cube (exact, same as direct). Larger theta is faster and less
// accurate; 0.5 is a common default.

// A cube of the octree. Internal nodes have 8 children stored consecutively starting
// at `child`. Leaves hold a linked list of bodies (normally just one; more only when
// bodies are so close together that the tree hits MAX_DEPTH).
struct OctNode {
    double cx, cy, cz, half;  // Center and half-width of the cube
    double mass;              // Total mass inside the cube
    double mx, my, mz;        // Center of mass of the cube
    int child;                // Index of first child, or -1 for a leaf
    int first;                // First body in this leaf, or -1
};

class BarnesHut {
public:
    explicit BarnesHut(double theta) : theta_sq(theta * theta) {}
    void build_tree(const vector<Body>& bodies){ build(bodies); }
    void walk_tree(vector<Body>& bodies, int i) const { accumulate(bodies, i); }

    void calc_acc(vector<Body>& bodies){
        build(bodies);

        int N = bodies.size();
        #pragma omp parallel for schedule(dynamic, 64) if(N >= PARALLEL_THRESHOLD)
        for(int i = 0; i < N; i++){
            accumulate(bodies, i);
        }
    }

private:
    static const int MAX_DEPTH = 48;

    double theta_sq;
    vector<OctNode> nodes;
    vector<int> next_in_leaf;
    static const int SPLIT_DEPTH = 3;
    vector<vector<OctNode>> local;   // one scratch tree per top-level cell

    static int make_node(vector<OctNode>& arena, double cx, double cy, double cz, double half){
        OctNode node = {cx, cy, cz, half, 0.0, 0.0, 0.0, 0.0, -1, -1};
        arena.push_back(node);
        return (int)arena.size() - 1;
    }

    // Bit 0 = upper half in x, bit 1 = upper half in y, bit 2 = upper half in z
    static int octant(const OctNode& node, double x, double y, double z){
        return (x >= node.cx ? 1 : 0) + (y >= node.cy ? 2 : 0) + (z >= node.cz ? 4 : 0);
    }

     static void subdivide(vector<OctNode>& arena, int index){
        double half = arena[index].half / 2;
        double cx = arena[index].cx, cy = arena[index].cy, cz = arena[index].cz;
        int child = -1;
        for(int k = 0; k < 8; k++){
            int created = make_node(arena, cx + ((k & 1) ? half : -half),
                                           cy + ((k & 2) ? half : -half),
                                           cz + ((k & 4) ? half : -half), half);
            if(k == 0){
                child = created;
            }
        }
        arena[index].child = child;
    }

    // Insert body i into the tree whose root is arena[0], which sits at depth start_depth.
    // next_in_leaf[i] is only written by the thread that owns body i, so this is race-free
    // as long as each body is inserted into exactly one arena.
    void insert(vector<OctNode>& arena, const vector<Body>& bodies, int i, int start_depth){
        int index = 0;
        int depth = start_depth;
        while(true){
            if(arena[index].child >= 0){
                index = arena[index].child + octant(arena[index], bodies[i].x, bodies[i].y, bodies[i].z);
                depth++;
                continue;
            }
            if(arena[index].first < 0){
                arena[index].first = i;
                return;
            }
            if(depth >= MAX_DEPTH){
                next_in_leaf[i] = arena[index].first;
                arena[index].first = i;
                return;
            }
            int existing = arena[index].first;
            arena[index].first = -1;
            subdivide(arena, index);
            const Body& e = bodies[existing];
            arena[arena[index].child + octant(arena[index], e.x, e.y, e.z)].first = existing;
        }
    }

    // Mass and center of mass for arena[0..last), children before parents.
    void compute_moments(vector<OctNode>& arena, const vector<Body>& bodies, int last) const {
        for(int index = last - 1; index >= 0; index--){
            OctNode& node = arena[index];
            double mass = 0.0, mx = 0.0, my = 0.0, mz = 0.0;
            if(node.child >= 0){
                for(int c = node.child; c < node.child + 8; c++){
                    mass += arena[c].mass;
                    mx += arena[c].mass * arena[c].mx;
                    my += arena[c].mass * arena[c].my;
                    mz += arena[c].mass * arena[c].mz;
                }
            }
            else{
                for(int j = node.first; j >= 0; j = next_in_leaf[j]){
                    mass += bodies[j].mass;
                    mx += bodies[j].mass * bodies[j].x;
                    my += bodies[j].mass * bodies[j].y;
                    mz += bodies[j].mass * bodies[j].z;
                }
            }
            node.mass = mass;
            if(mass > 0.0){
                node.mx = mx / mass;
                node.my = my / mass;
                node.mz = mz / mass;
            }
        }
    }


    void build(const vector<Body>& bodies){
        int N = bodies.size();
        nodes.clear();
        next_in_leaf.assign(N, -1);

        const vector<int> sources = massive_bodies(bodies);
        if(sources.empty()){
            make_node(nodes, 0.0, 0.0, 0.0, 1.0);
            return;
        }
        int S = sources.size();

        // Bounding cube: unchanged from your version, except the root is made with
        // make_node(nodes, ...)
        const Body& first = bodies[sources[0]];
        double lo[3] = {first.x, first.y, first.z};
        double hi[3] = {first.x, first.y, first.z};
        for(int i : sources){
            const Body& body = bodies[i];
            double p[3] = {body.x, body.y, body.z};
            for(int d = 0; d < 3; d++){
                lo[d] = min(lo[d], p[d]);
                hi[d] = max(hi[d], p[d]);
            }
        }
        double half = max(hi[0] - lo[0], max(hi[1] - lo[1], hi[2] - lo[2])) * 0.5 * 1.0001 + 1e-12;
        make_node(nodes, (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2, half);

        // Split the top levels serially (at most 585 nodes). Small runs use depth 0:
        // one cell, so the same code path is just the serial build.
        int depth = S >= PARALLEL_THRESHOLD ? SPLIT_DEPTH : 0;
        int cell_start = 0, cell_end = 1;
        for(int level = 0; level < depth; level++){
            for(int index = cell_start; index < cell_end; index++){
                subdivide(nodes, index);
            }
            cell_start = cell_end;
            cell_end = (int)nodes.size();
        }
        int cells = cell_end - cell_start;

        //Find each source's cell, then group sources by cell. The counting sort is
        //stable, so every cell sees its bodies in the same order as a serial build.
        vector<int> cell(S);
        #pragma omp parallel for schedule(static) if(S >= PARALLEL_THRESHOLD)
        for(int s = 0; s < S; s++){
            const Body& body = bodies[sources[s]];
            int index = 0;
            for(int level = 0; level < depth; level++){
                index = nodes[index].child + octant(nodes[index], body.x, body.y, body.z);
            }
            cell[s] = index - cell_start;
        }
        vector<int> cell_first(cells + 1, 0), order(S);
        for(int s = 0; s < S; s++) cell_first[cell[s] + 1]++;
        for(int c = 0; c < cells; c++) cell_first[c + 1] += cell_first[c];
        vector<int> next_slot(cell_first.begin(), cell_first.end() - 1);
        for(int s = 0; s < S; s++) order[next_slot[cell[s]]++] = sources[s];

        //Build every cell's subtree (and its moments) in parallel, in its own arena
        local.resize(cells);
        #pragma omp parallel for schedule(dynamic, 1) if(S >= PARALLEL_THRESHOLD)
        for(int c = 0; c < cells; c++){
            vector<OctNode>& arena = local[c];
            arena.clear();
            const OctNode& slot = nodes[cell_start + c];
            make_node(arena, slot.cx, slot.cy, slot.cz, slot.half);
            for(int k = cell_first[c]; k < cell_first[c + 1]; k++){
                insert(arena, bodies, order[k], depth);
            }
            compute_moments(arena, bodies, (int)arena.size());
        }

        // A subtree's root fills its slot in the top tree; its other nodes are
        // appended, so local index i >= 1 becomes offset[c] + i - 1 and child indices shift.
        vector<int> offset(cells + 1);
        offset[0] = (int)nodes.size();
        for(int c = 0; c < cells; c++){
            offset[c + 1] = offset[c] + (int)local[c].size() - 1;
        }
        nodes.resize(offset[cells]);
        #pragma omp parallel for schedule(dynamic, 1) if(S >= PARALLEL_THRESHOLD)
        for(int c = 0; c < cells; c++){
            const vector<OctNode>& arena = local[c];
            for(size_t i = 0; i < arena.size(); i++){
                OctNode node = arena[i];
                if(node.child >= 0){
                    node.child += offset[c] - 1;
                }
                nodes[i == 0 ? cell_start + c : offset[c] + (int)i - 1] = node;
            }
        }

        compute_moments(nodes, bodies, cell_start);
    }

    void accumulate(vector<Body>& bodies, int i) const {
        double xi = bodies[i].x, yi = bodies[i].y, zi = bodies[i].z;
        double ax = 0.0, ay = 0.0, az = 0.0;

        //Depth-first traversal. Each step pops 1 node and pushes at most 8,
        //so the stack never needs more than 7 * MAX_DEPTH + 8 entries.
        int stack[7 * MAX_DEPTH + 16];
        int top = 0;
        stack[top++] = 0;

        while(top > 0){
            const OctNode& node = nodes[stack[--top]];
            if(node.mass == 0.0){
                continue;
            }

            if(node.child < 0){
                //Leaf: sum its bodies exactly
                for(int j = node.first; j >= 0; j = next_in_leaf[j]){
                    if(j == i){
                        continue;
                    }
                    double dx = bodies[j].x - xi;
                    double dy = bodies[j].y - yi;
                    double dz = bodies[j].z - zi;
                    double rsquared = dx*dx + dy*dy + dz*dz + eps*eps;
                    double factor = G * bodies[j].mass / (rsquared * sqrt(rsquared));
                    ax += factor * dx;
                    ay += factor * dy;
                    az += factor * dz;
                }
                continue;
            }

            double dx = node.mx - xi;
            double dy = node.my - yi;
            double dz = node.mz - zi;
            double dist_sq = dx*dx + dy*dy + dz*dz;
            double size = 2.0 * node.half;
            bool contains_i = fabs(xi - node.cx) <= node.half &&
                              fabs(yi - node.cy) <= node.half &&
                              fabs(zi - node.cz) <= node.half;

            //Opening criterion: if the cube looks small from here (size / distance < theta),
            //treat the whole cube as one point mass at its center of mass.
            if(!contains_i && size * size < theta_sq * dist_sq){
                double rsquared = dist_sq + eps*eps;
                double factor = G * node.mass / (rsquared * sqrt(rsquared));
                ax += factor * dx;
                ay += factor * dy;
                az += factor * dz;
            }
            else{
                for(int c = node.child; c < node.child + 8; c++){
                    stack[top++] = c;
                }
            }
        }

        bodies[i].ax = ax;
        bodies[i].ay = ay;
        bodies[i].az = az;
    }
};

// ---------------------------------------------------------------------------
// Black holes: Paczynski-Wiita pseudo-Newtonian potential
// ---------------------------------------------------------------------------
//
// With --light-speed c, a black hole of mass M has Schwarzschild radius r_s = 2GM/c^2 and
// pulls with the potential  Phi = -GM / (r - r_s)  (Paczynski & Wiita 1980) instead of
// -GM / r. This one-line change reproduces key effects of a real (non-spinning) black
// hole: circular orbits are unstable inside 3 r_s (the innermost stable circular orbit),
// anything with too little angular momentum plunges in, and orbits precess, so
// a stream of debris swings around and crosses itself. Far away it is ordinary gravity.
// The force is not softened: a black hole is a point, and bodies are swallowed (with
// --collisions sinks) before they reach r_s.
//
// Black holes are few, so every body is checked against each of them: O(N * holes),
// parallel over bodies, each thread writing only its own body's acceleration. This runs
// after the main gravity solver, which leaves relativistic black holes out.
void black_hole_forces(vector<Body>& bodies){
    if(light_speed <= 0.0){
        return;
    }
    vector<int> holes;
    for(int i = 0; i < (int)bodies.size(); i++){
        if(relativistic_black_hole(bodies[i]) && bodies[i].mass > 0.0){
            holes.push_back(i);
        }
    }
    if(holes.empty()){
        return;
    }

    int N = bodies.size();
    #pragma omp parallel for schedule(static) if(N >= PARALLEL_THRESHOLD)
    for(int i = 0; i < N; i++){
        double ax = 0.0, ay = 0.0, az = 0.0;
        for(int h : holes){
            if(h == i){
                continue;
            }
            double dx = bodies[h].x - bodies[i].x;
            double dy = bodies[h].y - bodies[i].y;
            double dz = bodies[h].z - bodies[i].z;
            double r = sqrt(dx*dx + dy*dy + dz*dz);
            if(r == 0.0){
                continue;
            }
            double rs = 2.0 * G * bodies[h].mass / (light_speed * light_speed);
            //|a| = GM / (r - r_s)^2, kept finite in case a body gets inside r_s
            double gap = max(r - rs, 0.01 * rs);
            double factor = G * bodies[h].mass / (gap * gap * r);
            ax += factor * dx;
            ay += factor * dy;
            az += factor * dz;
        }
        bodies[i].ax += ax;
        bodies[i].ay += ay;
        bodies[i].az += az;
    }
}

// ---------------------------------------------------------------------------
// Leapfrog Integration (Kick Drift Kick)
// ---------------------------------------------------------------------------

void compute_forces(vector<Body>& bodies, const string& gravity, BarnesHut& barnes_hut) {
    if (gravity == "barnes-hut") {
        barnes_hut.calc_acc(bodies);
    } else {
        calc_acc_direct(bodies);
    }
    black_hole_forces(bodies);
}

void kick(vector<Body>& bodies, double h) {
    int N = bodies.size();
    #pragma omp parallel for schedule(static) if(N >= PARALLEL_THRESHOLD)
    for (int i = 0; i < N; i++) {
        bodies[i].vx += bodies[i].ax * h;
        bodies[i].vy += bodies[i].ay * h;
        bodies[i].vz += bodies[i].az * h;
    }
}

void drift(vector<Body>& bodies, double h) {
    int N = bodies.size();
    #pragma omp parallel for schedule(static) if(N >= PARALLEL_THRESHOLD)
    for (int i = 0; i < N; i++) {
        bodies[i].x += bodies[i].vx * h;
        bodies[i].y += bodies[i].vy * h;
        bodies[i].z += bodies[i].vz * h;
    }
}

// ---------------------------------------------------------------------------
// Collisions: spatial hash grid, parallel detection, serial resolution
// ---------------------------------------------------------------------------
//
// Broad phase: bodies are put into cubic grid cells of width 2 * max_radius, so two
// overlapping bodies are always in the same or adjacent cells. Each body then only
// checks the 27 cells around it instead of every other body, which is roughly O(N).
//
// Race conditions: resolving a collision changes BOTH bodies, so two threads handling
// pairs (a, b) and (b, c) at the same time would race on b. Instead:
//   1. Detection (the expensive part) runs in parallel and only reads positions.
//      Each thread records the overlapping pairs (i, j), i < j, that it finds.
//   2. Resolution runs serially over that short list in a fixed order, exactly like
//      the original pairwise loop. Each collision stays exactly momentum- and (for
//      e = 1) energy-conserving, and runs are reproducible.
//
// (A fully parallel alternative where each body sums its own impulses from all its
// contacts at once avoids the race too, but adds energy when a body touches several
// others in the same step, so it isn't used.)
//
// Outcomes:
//   bounce - bodies are pushed apart and get an impulse with restitution e
//   merge  - bodies combine into one, conserving mass, momentum and volume
//   sinks  - only black holes collide: a black hole swallows any body inside its radius
//            (its capture radius), conserving mass and momentum. Everything else is
//            collisionless, as stars and dark matter are in a galaxy. Like the "sink
//            particles" of star-formation codes, the capture radius stays fixed as the
//            black hole grows: it is set by the simulation's resolution, not by the
//            (far smaller) event horizon. Growing it with mass would be a runaway: a
//            bigger black hole would swallow faster and soon eat its whole galaxy.

enum class CollisionMode { None, Bounce, Merge, Sinks, Fragment };

struct FragmentParams {
    int pieces = 6;          // fragments per destroyed pair
    double threshold = 1.0;  // shatter when impact energy >= threshold * binding
    double efficiency = 0.5; // fraction of impact energy that becomes fragment motion
    double min_mass = 3e-10;   // bodies lighter than this never shatter (--frag-min-mass); 0 = off
};

class CollisionSolver {
public:
    void configure_fragmentation(const FragmentParams& params, int first_free_id,
                                 int max_bodies, uint32_t seed){
        frag = params;
        next_id = first_free_id;
        capacity = max_bodies;
        rng.seed(seed);
    }

    void collide(vector<Body>& bodies, CollisionMode mode, double e){
        int N = bodies.size();
        contacts.clear();
        if(mode == CollisionMode::None || N < 2){
            return;
        }
        if(mode == CollisionMode::Sinks){
            accrete_into_black_holes(bodies);
            return;
        }

        double max_radius = 0.0;
        for(const Body& body : bodies){
            max_radius = max(max_radius, body.radius);
        }
        if(max_radius <= 0.0){
            return;
        }

        build_grid(bodies, 2.0 * max_radius);
        find_contacts(bodies);

        if(mode == CollisionMode::Bounce){
            for(const pair<int, int>& contact : contacts){
                bounce(bodies[contact.first], bodies[contact.second], e);
            }
            return;
        }

        if(mode == CollisionMode::Fragment){
            vector<char> destroyed(N, 0);
            vector<Body> born;
            for(const pair<int, int>& contact : contacts){
                int i = contact.first, j = contact.second;
                if(destroyed[i] || destroyed[j] || !overlapping(bodies[i], bodies[j])){
                    continue;
                }
                if(shatters(bodies[i], bodies[j])){
                    fragment(bodies[i], bodies[j], born);
                    destroyed[i] = destroyed[j] = 1;
                }
                else{
                    bounce(bodies[i], bodies[j], e);
                }
            }
            remove_absorbed(bodies, destroyed);
            bodies.insert(bodies.end(), born.begin(), born.end());
            return;
        }

        //Merge: the heavier body (lower index on a tie) absorbs the other. A body that was
        //absorbed earlier this step is skipped; one that grew may now overlap new bodies,
        //which the next step's detection picks up.
        vector<char> absorbed(N, 0);
        for(const pair<int, int>& contact : contacts){
            int i = contact.first, j = contact.second;
            if(absorbed[i] || absorbed[j] || !overlapping(bodies[i], bodies[j])){
                continue;
            }
            int keep = bodies[j].mass > bodies[i].mass ? j : i;
            int gone = keep == i ? j : i;
            merge(bodies[keep], bodies[gone]);
            absorbed[gone] = 1;
        }
        remove_absorbed(bodies, absorbed);
    }

    // The pairs found by the last call to collide() (useful for testing).
    const vector<pair<int, int>>& last_contacts() const {
        return contacts;
    }

private:
    double inv_cell = 0.0;
    size_t mask = 0;
    vector<int64_t> cell_x, cell_y, cell_z;  // Grid cell of each body
    vector<int> bucket_start;                // Start of each hash bucket in `sorted`
    vector<int> sorted;                      // Body indices grouped by bucket
    vector<pair<int, int>> contacts;         // Overlapping pairs found this step
    FragmentParams frag;
    int next_id = 0;
    int capacity = 0;
    mt19937 rng;

    static int64_t cell_of(double coordinate, double inv_cell){
        //Clamp so that bodies flung very far away can't overflow the integer conversion.
        double c = floor(coordinate * inv_cell);
        c = max(-1e15, min(1e15, c));
        return (int64_t)c;
    }

    size_t bucket(int64_t cx, int64_t cy, int64_t cz) const {
        uint64_t h = (uint64_t)cx * 0x9E3779B97F4A7C15ULL
                   ^ (uint64_t)cy * 0xC2B2AE3D27D4EB4FULL
                   ^ (uint64_t)cz * 0x165667B19E3779F9ULL;
        h ^= h >> 32;
        return (size_t)(h & mask);
    }

    void build_grid(const vector<Body>& bodies, double cell_size){
        int N = bodies.size();
        inv_cell = 1.0 / cell_size;

        //A hash table with ~2N buckets keeps each bucket short. Different cells can share a
        //bucket, so lookups below also check the stored cell coordinates.
        size_t table_size = 1;
        while(table_size < 2 * (size_t)N){
            table_size <<= 1;
        }
        mask = table_size - 1;

        cell_x.resize(N);
        cell_y.resize(N);
        cell_z.resize(N);
        vector<size_t> body_bucket(N);
        bucket_start.assign(table_size + 1, 0);

        for(int i = 0; i < N; i++){
            cell_x[i] = cell_of(bodies[i].x, inv_cell);
            cell_y[i] = cell_of(bodies[i].y, inv_cell);
            cell_z[i] = cell_of(bodies[i].z, inv_cell);
            body_bucket[i] = bucket(cell_x[i], cell_y[i], cell_z[i]);
            bucket_start[body_bucket[i] + 1]++;
        }
        for(size_t b = 0; b < table_size; b++){
            bucket_start[b + 1] += bucket_start[b];
        }

        //Counting sort of bodies by bucket
        sorted.resize(N);
        vector<int> fill(bucket_start.begin(), bucket_start.end() - 1);
        for(int i = 0; i < N; i++){
            sorted[fill[body_bucket[i]]++] = i;
        }
    }

    static void remove_absorbed(vector<Body>& bodies, const vector<char>& absorbed){
        int alive = 0;
        for(size_t i = 0; i < bodies.size(); i++){
            if(!absorbed[i]){
                bodies[alive++] = bodies[i];
            }
        }
        bodies.resize(alive);
    }

    // Black holes are few (usually 1 or 2), so every body is simply checked against every
    // black hole: O(N * holes), in parallel over bodies. The swallowing itself is serial.
    void accrete_into_black_holes(vector<Body>& bodies){
        int N = bodies.size();
        vector<int> holes;
        for(int i = 0; i < N; i++){
            if(bodies[i].type == BLACK_HOLE){
                holes.push_back(i);
            }
        }
        if(holes.empty()){
            return;
        }

        #pragma omp parallel if(N >= PARALLEL_THRESHOLD)
        {
            vector<pair<int, int>> local;

            #pragma omp for schedule(static) nowait
            for(int i = 0; i < N; i++){
                for(int h : holes){
                    //Record (hole, body); a pair of black holes is recorded once.
                    if(h == i || (bodies[i].type == BLACK_HOLE && i < h)){
                        continue;
                    }
                    if(overlapping(bodies[h], bodies[i])){
                        local.push_back(make_pair(h, i));
                    }
                }
            }

            #pragma omp critical
            contacts.insert(contacts.end(), local.begin(), local.end());
        }
        sort(contacts.begin(), contacts.end());

        vector<char> absorbed(N, 0);
        for(const pair<int, int>& contact : contacts){
            int h = contact.first, i = contact.second;
            if(absorbed[h] || absorbed[i] || !overlapping(bodies[h], bodies[i])){
                continue;
            }
            //A black hole always wins against a star; between two black holes the
            //heavier one keeps its ID.
            int keep = h, gone = i;
            if(bodies[i].type == BLACK_HOLE && bodies[i].mass > bodies[h].mass){
                swap(keep, gone);
            }
            //merge() keeps the combined volume, so swallowing a star (radius 0) leaves the
            //capture radius unchanged and two black holes combine their capture volumes.
            merge(bodies[keep], bodies[gone]);
            absorbed[gone] = 1;
        }
        remove_absorbed(bodies, absorbed);
    }

    static bool overlapping(const Body& a, const Body& b){
        double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        double radii_sum = a.radius + b.radius;
        return dx*dx + dy*dy + dz*dz < radii_sum*radii_sum;
    }

    void find_contacts(const vector<Body>& bodies){
        int N = bodies.size();

        #pragma omp parallel if(N >= PARALLEL_THRESHOLD)
        {
            vector<pair<int, int>> local;

            #pragma omp for schedule(dynamic, 64) nowait
            for(int i = 0; i < N; i++){
                for(int64_t ox = -1; ox <= 1; ox++){
                    for(int64_t oy = -1; oy <= 1; oy++){
                        for(int64_t oz = -1; oz <= 1; oz++){
                            int64_t cx = cell_x[i] + ox;
                            int64_t cy = cell_y[i] + oy;
                            int64_t cz = cell_z[i] + oz;
                            size_t b = bucket(cx, cy, cz);

                            for(int k = bucket_start[b]; k < bucket_start[b + 1]; k++){
                                int j = sorted[k];
                                //j > i records every pair once; the cell check skips bodies
                                //from other cells that happen to share this hash bucket.
                                if(j <= i || cell_x[j] != cx || cell_y[j] != cy || cell_z[j] != cz){
                                    continue;
                                }
                                if(overlapping(bodies[i], bodies[j])){
                                    local.push_back(make_pair(i, j));
                                }
                            }
                        }
                    }
                }
            }

            #pragma omp critical
            contacts.insert(contacts.end(), local.begin(), local.end());
        }

        //Threads finish in any order; sorting makes the resolution order deterministic.
        sort(contacts.begin(), contacts.end());
    }

    static void bounce(Body& a, Body& b, double e){
        //Recompute the overlap: an earlier collision this step may have moved a or b.
        double dx = b.x - a.x;
        double dy = b.y - a.y;
        double dz = b.z - a.z;

        double dist_sq = dx*dx + dy*dy + dz*dz;
        double radii_sum = a.radius + b.radius;

        //If the distance squared between two bodies is less than their radii_sum squared,
        //Then there is a collision
        if(dist_sq >= radii_sum*radii_sum){
            return;
        }

        double dist = sqrt(dist_sq);

        //Find the normal vector to the collision (points from a to b)
        double nx, ny, nz;
        if(dist > 1e-12){
            nx = dx / dist;
            ny = dy / dist;
            nz = dz / dist;
        }
        else{
            // Handle bodies at exactly the same position
            nx = 1.0;
            ny = 0.0;
            nz = 0.0;
            dist = 0.0;
        }

        double inv_ma = 1.0 / a.mass;
        double inv_mb = 1.0 / b.mass;
        double inv_reduced_mass = inv_ma + inv_mb;

        double overlap = radii_sum - dist;

        //Push them apart along the normal so they aren't overlapping anymore:
        //a moves backwards (-n), b moves forwards (+n), and lighter bodies move further.
        double push_a = overlap * inv_ma / inv_reduced_mass;
        double push_b = overlap * inv_mb / inv_reduced_mass;
        a.x -= nx * push_a;  a.y -= ny * push_a;  a.z -= nz * push_a;
        b.x += nx * push_b;  b.y += ny * push_b;  b.z += nz * push_b;

        //Calculate relative velocity along collision normal
        double velocity_normal = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny + (b.vz - a.vz) * nz;

        //Only apply impulse if bodies are approaching each other
        if(velocity_normal < 0.0){
            double J = -(1.0 + e) * velocity_normal / inv_reduced_mass;

            a.vx -= J * nx * inv_ma;  a.vy -= J * ny * inv_ma;  a.vz -= J * nz * inv_ma;
            b.vx += J * nx * inv_mb;  b.vy += J * ny * inv_mb;  b.vz += J * nz * inv_mb;
        }
    }

    // `keep` absorbs `gone`: total mass and momentum are conserved, the new body sits at
    // the pair's center of mass, and its volume is the sum of both volumes (so two bodies
    // of the same density produce a body of that density).
    static void merge(Body& keep, const Body& gone){
        double mass = keep.mass + gone.mass;
        if(mass <= 0.0){
            return;  // two massless test particles: nothing to combine
        }
        double wk = keep.mass / mass, wg = gone.mass / mass;
        keep.x = wk * keep.x + wg * gone.x;
        keep.y = wk * keep.y + wg * gone.y;
        keep.z = wk * keep.z + wg * gone.z;
        keep.vx = wk * keep.vx + wg * gone.vx;
        keep.vy = wk * keep.vy + wg * gone.vy;
        keep.vz = wk * keep.vz + wg * gone.vz;
        keep.radius = cbrt(keep.radius * keep.radius * keep.radius +
                           gone.radius * gone.radius * gone.radius);
        keep.mass = mass;
    }

    bool shatters(const Body& a, const Body& b) const {
        if(a.mass < frag.min_mass || b.mass < frag.min_mass){
            return false;  // too small to break further ("dust"): the pair bounces instead
        }
        if(a.type == BLACK_HOLE || b.type == BLACK_HOLE){
            return false;
        }
        if(a.radius <= 0.0 || b.radius <= 0.0){
            return false;  // a point mass has infinite binding energy
        }
        if(next_id + (frag.pieces - 2) > capacity){
            return false;  // out of IDs
        }
        double dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        double dvx = b.vx - a.vx, dvy = b.vy - a.vy, dvz = b.vz - a.vz;
        if(dvx*dx + dvy*dy + dvz*dz >= 0.0){
            return false;  // separating
        }
        double mu = a.mass * b.mass / (a.mass + b.mass);
        double impact = 0.5 * mu * (dvx*dvx + dvy*dvy + dvz*dvz);
        double binding = 0.6 * G * (a.mass * a.mass / a.radius + b.mass * b.mass / b.radius);
        return impact >= frag.threshold * binding;
    }

    void fragment(const Body& a, const Body& b, vector<Body>& born){
        const int n = frag.pieces;
        const double M = a.mass + b.mass;
        const double wa = a.mass / M, wb = b.mass / M;

        // Conserved exactly: total mass, center of mass position, total momentum
        double Rx = wa*a.x + wb*b.x, Ry = wa*a.y + wb*b.y, Rz = wa*a.z + wb*b.z;
        double Vx = wa*a.vx + wb*b.vx, Vy = wa*a.vy + wb*b.vy, Vz = wa*a.vz + wb*b.vz;

        double dvx = b.vx - a.vx, dvy = b.vy - a.vy, dvz = b.vz - a.vz;
        double impact = 0.5 * (a.mass * b.mass / M) * (dvx*dvx + dvy*dvy + dvz*dvz);
        double total_radius = cbrt(a.radius*a.radius*a.radius + b.radius*b.radius*b.radius);

        normal_distribution<double> gauss(0.0, 1.0);
        uniform_real_distribution<double> unit(0.0, 1.0);

        //1. Masses: power law with slope 11/6, heaviest first, normalized to M
        vector<double> mass(n);
        double sum = 0.0;
        for(int k = 0; k < n; k++){
            mass[k] = pow(0.05 + 0.95 * unit(rng), -1.2);
            sum += mass[k];
        }
        sort(mass.begin(), mass.end(), [](double p, double q){ return p > q; });
        for(double& m : mass){
            m *= M / sum;
        }

        //2. Positions: random, non-overlapping, then shifted so the center of mass is R
        vector<double> radius(n), px(n), py(n), pz(n);
        double reach = 2.0 * total_radius;
        for(int k = 0; k < n; k++){
            radius[k] = total_radius * cbrt(mass[k] / M);
            for(int tries = 1; ; tries++){
                double gx = gauss(rng), gy = gauss(rng), gz = gauss(rng);
                double scale = reach * cbrt(unit(rng)) / sqrt(gx*gx + gy*gy + gz*gz);
                double x = gx * scale, y = gy * scale, z = gz * scale;
                bool clear = true;
                for(int j = 0; j < k && clear; j++){
                    double ddx = x - px[j], ddy = y - py[j], ddz = z - pz[j];
                    double gap = radius[k] + radius[j];
                    clear = ddx*ddx + ddy*ddy + ddz*ddz >= gap*gap;
                }
                if(clear){
                    px[k] = x;  py[k] = y;  pz[k] = z;
                    break;
                }
                if(tries % 50 == 0){
                    reach *= 1.2;  // crowded: allow a larger region
                }
            }
        }
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for(int k = 0; k < n; k++){
            cx += mass[k] * px[k] / M;  cy += mass[k] * py[k] / M;  cz += mass[k] * pz[k] / M;
        }
        for(int k = 0; k < n; k++){
            px[k] += Rx - cx;  py[k] += Ry - cy;  pz[k] += Rz - cz;
        }

        //3. Velocities
        vector<double> wx(n), wy(n), wz(n);
        double weight = 0.0;  // sum of m_k |x_k - R|^2
        for(int k = 0; k < n; k++){
            wx[k] = px[k] - Rx;  wy[k] = py[k] - Ry;  wz[k] = pz[k] - Rz;
            weight += mass[k] * (wx[k]*wx[k] + wy[k]*wy[k] + wz[k]*wz[k]);
        }
        double speed = weight > 0.0 ? sqrt(2.0 * frag.efficiency * impact / weight) : 0.0;

        //4. Emit: heaviest fragment keeps the heavier parent's ID, second keeps the lighter's
        const Body& heavy = a.mass >= b.mass ? a : b;
        const Body& light = a.mass >= b.mass ? b : a;
        for(int k = 0; k < n; k++){
            int id = k == 0 ? heavy.id : (k == 1 ? light.id : next_id++);
            born.push_back(make_body(id, mass[k], radius[k], px[k], py[k], pz[k],
                                     Vx + speed * wx[k], Vy + speed * wy[k], Vz + speed * wz[k],
                                     heavy.type));
        }
    }
};

// ---------------------------------------------------------------------------
// Diagnostics, conservation of energy and momentum
// ---------------------------------------------------------------------------

struct Diagnostics {
    double kinetic = 0, potential = 0;
    double px = 0, py = 0, pz = 0;   // linear momentum
    double lx = 0, ly = 0, lz = 0;   // angular momentum about the origin
    double total() const { return kinetic + potential; }
};

Diagnostics measure(const vector<Body>& bodies) {
    Diagnostics d;
    int N = bodies.size();

    for (const Body& b : bodies) {
        double v2 = b.vx*b.vx + b.vy*b.vy + b.vz*b.vz;
        d.kinetic += 0.5 * b.mass * v2;
        d.px += b.mass * b.vx;  d.py += b.mass * b.vy;  d.pz += b.mass * b.vz;
        d.lx += b.mass * (b.y * b.vz - b.z * b.vy);
        d.ly += b.mass * (b.z * b.vx - b.x * b.vz);
        d.lz += b.mass * (b.x * b.vy - b.y * b.vx);
    }

    // Pairwise softened potential over normal massive bodies, O(N^2) but only run at sample steps
    double pe = 0.0;
    #pragma omp parallel for reduction(+:pe) schedule(dynamic, 64) if(N >= PARALLEL_THRESHOLD)
    for (int i = 0; i < N; i++) {
        if (bodies[i].mass <= 0.0 || relativistic_black_hole(bodies[i])) continue;
        for (int j = i + 1; j < N; j++) {
            if (bodies[j].mass <= 0.0 || relativistic_black_hole(bodies[j])) continue;
            double dx = bodies[j].x - bodies[i].x;
            double dy = bodies[j].y - bodies[i].y;
            double dz = bodies[j].z - bodies[i].z;
            pe -= G * bodies[i].mass * bodies[j].mass / sqrt(dx*dx + dy*dy + dz*dz + eps*eps);
        }
    }

    // Paczynski-Wiita term: Phi = -GM/(r - r_s), matching black_hole_forces (same clamp)
    if (light_speed > 0.0) {
        for (int h = 0; h < N; h++) {
            if (!relativistic_black_hole(bodies[h]) || bodies[h].mass <= 0.0) continue;
            double rs = 2.0 * G * bodies[h].mass / (light_speed * light_speed);
            for (int i = 0; i < N; i++) {
                if (i == h || bodies[i].mass <= 0.0) continue;
                if (relativistic_black_hole(bodies[i]) && i < h) continue;  // count a BH pair once
                double dx = bodies[h].x - bodies[i].x;
                double dy = bodies[h].y - bodies[i].y;
                double dz = bodies[h].z - bodies[i].z;
                double r = sqrt(dx*dx + dy*dy + dz*dz);
                pe -= G * bodies[h].mass * bodies[i].mass / max(r - rs, 0.01 * rs);
            }
        }
    }
    d.potential = pe;
    return d;
}

// ---------------------------------------------------------------------------
// Command line, presets and input/output
// ---------------------------------------------------------------------------

int positive_integer(const string& value) {
    size_t consumed;
    int result = stoi(value, &consumed);
    if (consumed != value.size() || result <= 0) {
        throw invalid_argument("Expected a positive integer, got: " + value);
    }
    return result;
}

uint32_t seed_value(const string& value) {
    size_t consumed;
    unsigned long long result = stoull(value, &consumed);
    if (consumed != value.size() || value[0] == '-' || result > 0xFFFFFFFFULL) {
        throw invalid_argument("Seed must be an integer from 0 to 4294967295: " + value);
    }
    return (uint32_t)result;
}

double finite_number(const string& value, const string& what) {
    size_t consumed;
    double result;
    try {
        result = stod(value, &consumed);
    } catch (const exception&) {
        throw invalid_argument(what + " must be a number: " + value);
    }
    if (consumed != value.size() || !isfinite(result)) {
        throw invalid_argument(what + " must be a finite number: " + value);
    }
    return result;
}

double valid_restitution(const string& value) {
    double result = finite_number(value, "Coefficient of restitution");
    if (result < 0.0 || result > 1.0) {
        throw invalid_argument("Coefficient of restitution must be between 0 and 1: " + value);
    }
    return result;
}

double valid_theta(const string& value) {
    double result = finite_number(value, "Theta");
    if (result <= 0.0 || result > 2.0) {
        throw invalid_argument("Theta must be greater than 0 and at most 2: " + value);
    }
    return result;
}

double positive_number(const string& value, const string& what) {
    double result = finite_number(value, what);
    if (result <= 0.0) {
        throw invalid_argument(what + " must be positive: " + value);
    }
    return result;
}

void write_frame(ostream& output, const vector<Body>& bodies, int step) {
    for (const Body& body : bodies) {
        output << step << ',' << step * dt << ',' << body.id << ','
               << body.mass << ',' << body.radius << ','
               << body.x << ',' << body.y << ',' << body.z << ',' << body.type << '\n';
    }
    if (!output) {
        throw runtime_error("Failed to write trajectory");
    }
}

// Binary trajectory (.nbody), much smaller and faster to load than CSV for big runs.
//
//   File header (32 bytes): char magic[8] = "NBODYBIN", uint32 version = 1,
//                           uint32 body_count, uint32 record_bytes = 24,
//                           uint32 frame_header_bytes = 16, uint64 reserved = 0
//   Each frame:  int64 step, float64 time, then body_count records:
//                float32 x, y, z, mass, radius; int8 type; 3 padding bytes
//
// Record k always describes the body with ID k. A body that has been merged away has
// type -1 (and NaN position). Every frame has the same size, so readers can
// memory-map the file as a fixed-shape array. All values are little-endian.
struct BinaryRecord {
    float x, y, z, mass, radius;
    int8_t type;
    uint8_t padding[3];
};
static_assert(sizeof(BinaryRecord) == 24, "BinaryRecord must be 24 bytes");

class BinaryTrajectoryWriter {
public:
    void open(const string& path, int body_count) {
        count = body_count;
        output.open(path, ios::binary);
        if (!output) {
            throw runtime_error("Cannot open output file: " + path);
        }
        const char magic[8] = {'N', 'B', 'O', 'D', 'Y', 'B', 'I', 'N'};
        uint32_t fields[4] = {1u, (uint32_t)count, (uint32_t)sizeof(BinaryRecord), 16u};
        uint64_t reserved = 0;
        output.write(magic, sizeof(magic));
        output.write(reinterpret_cast<const char*>(fields), sizeof(fields));
        output.write(reinterpret_cast<const char*>(&reserved), sizeof(reserved));
        check();
    }

    void write(const vector<Body>& bodies, int step) {
        const float nan = numeric_limits<float>::quiet_NaN();
        BinaryRecord removed = {nan, nan, nan, 0.0f, 0.0f, -1, {0, 0, 0}};
        records.assign(count, removed);
        for (const Body& body : bodies) {
            if (body.id < 0 || body.id >= count) throw runtime_error("Body ID out of range");
            BinaryRecord& record = records[body.id];
            record.x = (float)body.x;
            record.y = (float)body.y;
            record.z = (float)body.z;
            record.mass = (float)body.mass;
            record.radius = (float)body.radius;
            record.type = (int8_t)body.type;
        }
        int64_t step64 = step;
        double time = step * dt;
        output.write(reinterpret_cast<const char*>(&step64), sizeof(step64));
        output.write(reinterpret_cast<const char*>(&time), sizeof(time));
        output.write(reinterpret_cast<const char*>(records.data()),
                     records.size() * sizeof(BinaryRecord));
        check();
    }

    void close() {
        output.flush();
        check();
        output.close();
    }

private:
    ofstream output;
    int count = 0;
    vector<BinaryRecord> records;

    void check() {
        if (!output) {
            throw runtime_error("Failed to write binary trajectory");
        }
    }
};

static bool ends_with(const string& text, const string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static string trim(const string& text) {
    size_t start = text.find_first_not_of(" \t\r");
    size_t end = text.find_last_not_of(" \t\r");
    return start == string::npos ? "" : text.substr(start, end - start + 1);
}

static vector<string> split_csv_line(const string& line) {
    vector<string> fields;
    stringstream stream(line);
    string field;
    while (getline(stream, field, ',')) {
        fields.push_back(trim(field));
    }
    if (!line.empty() && line.back() == ',') {
        fields.push_back("");
    }
    return fields;
}

// Reads initial conditions, one body per row:
//
//     mass,x,y,z,vx,vy,vz[,radius | ,density]
//
// z and vz are optional (default 0, for flat 2D setups). Each body's size comes from
// a `radius` column, or a `density` column, or else `default_density`. An optional
// `type` column marks bodies as star (default), bh (black hole) or dark (dark matter).
// Mass 0 makes a massless test particle. Blank lines and lines starting with '#' are
// ignored. Bodies get IDs 0, 1, 2... in file order.
vector<Body> read_initial_conditions(const string& path, double default_density) {
    ifstream input(path);
    if (!input) {
        throw runtime_error("Cannot open input file: " + path);
    }

    string line;
    int line_number = 0;
    map<string, size_t> column;
    vector<string> header;
    while (getline(input, line)) {
        line_number++;
        string content = trim(line);
        if (content.empty() || content[0] == '#') {
            continue;
        }
        header = split_csv_line(content);
        break;
    }
    for (size_t k = 0; k < header.size(); k++) {
        if (column.count(header[k])) {
            throw invalid_argument("Input file: duplicate column '" + header[k] + "'");
        }
        column[header[k]] = k;
    }
    const char* known[] = {"mass", "x", "y", "z", "vx", "vy", "vz", "radius", "density", "type"};
    for (const string& name : header) {
        if (find(begin(known), end(known), name) == end(known)) {
            throw invalid_argument("Input file: unknown column '" + name +
                                   "' (expected mass,x,y,z,vx,vy,vz and optionally radius or density, type)");
        }
    }
    for (const char* name : {"mass", "x", "y", "vx", "vy"}) {
        if (!column.count(name)) {
            throw invalid_argument(string("Input file: missing required column '") + name + "'");
        }
    }
    if (column.count("radius") && column.count("density")) {
        throw invalid_argument("Input file: give either a radius or a density column, not both");
    }

    vector<Body> bodies;
    while (getline(input, line)) {
        line_number++;
        string content = trim(line);
        if (content.empty() || content[0] == '#') {
            continue;
        }
        vector<string> fields = split_csv_line(content);
        string where = "Input line " + to_string(line_number);
        if (fields.size() != header.size()) {
            throw invalid_argument(where + ": expected " + to_string(header.size()) +
                                   " values, got " + to_string(fields.size()));
        }
        auto value = [&](const string& name, double fallback) {
            return column.count(name) ? finite_number(fields[column[name]], where + " " + name)
                                      : fallback;
        };
        double mass = value("mass", 0.0);
        if (mass < 0.0) {
            throw invalid_argument(where + ": mass must not be negative");
        }
        int type = STAR;
        if (column.count("type")) {
            const string& name = fields[column["type"]];
            if (name == "star" || name == "0") {
                type = STAR;
            } else if (name == "bh" || name == "black_hole" || name == "1") {
                type = BLACK_HOLE;
            } else if (name == "dark" || name == "dark_matter" || name == "2") {
                type = DARK_MATTER;
            } else {
                throw invalid_argument(where + ": type must be star, bh or dark, got '" + name + "'");
            }
        }
        double radius;
        if (column.count("radius")) {
            radius = value("radius", 0.0);
            if (radius < 0.0) {
                throw invalid_argument(where + ": radius must not be negative");
            }
        } else {
            double density = value("density", default_density);
            if (density <= 0.0) {
                throw invalid_argument(where + ": density must be positive");
            }
            radius = radius_from_density(mass, density);
        }
        bodies.push_back(make_body((int)bodies.size(), mass, radius,
                                   value("x", 0.0), value("y", 0.0), value("z", 0.0),
                                   value("vx", 0.0), value("vy", 0.0), value("vz", 0.0), type));
    }
    if (bodies.empty()) {
        throw invalid_argument("Input file has no bodies: " + path);
    }
    return bodies;
}

vector<Body> solar_system() {
    // Masses in solar masses, distances in AU; angles are illustrative, not ephemerides.
    // All orbits are in the z = 0 plane (inclinations are ignored).
    const double masses[] = {1.660e-7, 2.447e-6, 3.003e-6, 3.227e-7,
                             9.545e-4, 2.858e-4, 4.366e-5, 5.151e-5};
    const double distances[] = {0.387, 0.723, 1.0, 1.524, 5.203, 9.537, 19.191, 30.069};
    const double angles[] = {0.0, 1.1, 2.2, 3.3, 4.0, 5.0, 5.7, 0.7};
    // Real radii in AU
    const double radii[] = {0.0000163, 0.00004045, 0.000042635, 0.00002266, 0.0004779, 0.0004027, 0.0001708, 0.000165};
    vector<Body> bodies;
    bodies.push_back(make_body(0, 1.0, 0.00465047, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0));
    for (size_t i = 0; i < 8; i++) {
        double r = distances[i];
        double c = cos(angles[i]);
        double s = sin(angles[i]);
        // Circular two-body speed for the same softened force used by calc_acc.
        double speed = sqrt(G * (1.0 + masses[i]) * r * r /
                            pow(r * r + eps * eps, 1.5));
        bodies.push_back(make_body((int)i + 1, masses[i], radii[i],
                                   r * c, r * s, 0.0, -speed * s, speed * c, 0.0));
    }
    return bodies;
}

// A cold, roughly uniform spherical cloud that collapses under its own gravity.
// Masses are spread log-uniformly over a factor of 25, and radii follow from density,
// so heavier bodies are bigger.
vector<Body> random_particles(int N, uint32_t seed, double density) {
    vector<Body> bodies;
    bodies.reserve(N);

    //Random number generator
    mt19937 gen(seed);

    //Initial positions: uniform inside a sphere of radius 5
    uniform_real_distribution<double> position(-5.0, 5.0);

    //Initial velocities: small random velocities, so the cloud collapses
    normal_distribution<double> velocity(0.0, 0.2);

    //Masses: log-uniform between 0.002 and 0.05
    uniform_real_distribution<double> log_mass(log(0.002), log(0.05));

    for (int i = 0; i < N; i++) {
        double x, y, z;
        do {
            x = position(gen);
            y = position(gen);
            z = position(gen);
        } while (x*x + y*y + z*z > 25.0);

        double vx = velocity(gen), vy = velocity(gen), vz = velocity(gen);
        double mass = exp(log_mass(gen));
        bodies.push_back(make_body(i, mass, radius_from_density(mass, density),
                                   x, y, z, vx, vy, vz));
    }
    return bodies;
}

// Shift positions and velocities so the center of mass is at rest at the origin.
void center_of_mass_frame(vector<Body>& bodies) {
    double total_mass = 0.0, x = 0.0, y = 0.0, z = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
    for (const Body& body : bodies) {
        total_mass += body.mass;
        x += body.mass * body.x;   y += body.mass * body.y;   z += body.mass * body.z;
        vx += body.mass * body.vx; vy += body.mass * body.vy; vz += body.mass * body.vz;
    }
    for (Body& body : bodies) {
        body.x -= x / total_mass;   body.y -= y / total_mass;   body.z -= z / total_mass;
        body.vx -= vx / total_mass; body.vy -= vy / total_mass; body.vz -= vz / total_mass;
    }
}

int run(int argc, char* argv[]) {
    int steps = 10000;
    int sample_every = 10;
    int particles = 1000;
    double e = 1.0;
    double theta = 0.5;
    double density = 300.0;
    bool has_seed = false;
    bool preset_given = false;
    int diag_every = 0;
    int fragments = 6, max_bodies = 0;
    double frag_threshold = 1.0, frag_efficiency = 0.5;
    double frag_min_mass = 0.0;
    uint32_t seed = 0;
    string output_path;
    string input_path;
    string preset = "default";
    string gravity = "direct";
    CollisionMode collisions = CollisionMode::Bounce;
    for (int i = 1; i < argc; i++) {
        string option = argv[i];
        if (option == "--help") {
            cout << "Usage: nbody_simulation [--output trajectory.csv]"
                 << " [--steps 10000] [--sample-every 10]"
                 << " [--preset default|solar-system | --input bodies.csv]"
                 << " [--particles 1000] [--seed N] [--density 300]"
                 << " [--collisions bounce|merge|sinks|fragment|none] [--e 1.0]"
                 << " [--gravity direct|barnes-hut] [--theta 0.5]"
                 << " [--dt 0.001] [--softening 0.01] [--light-speed C] [--diag-every N]"
                 << " [--fragments 6] [--frag-threshold 1.0] [--frag-efficiency 0.5] [--max-bodies N]"
                 << " [--frag-min-mass M] [--diag-every N]\n"
                 << "An --output path ending in .nbody is written in the binary format.\n";
            return 0;
        }
        const char* options[] = {"--output", "--steps", "--sample-every", "--preset", "--e",
                                 "--seed", "--particles", "--gravity", "--theta", "--input",
                                 "--density", "--collisions", "--dt", "--softening",
                                 "--light-speed", "--fragments", "--frag-threshold", "--frag-efficiency",
                                 "--max-bodies", "--frag-min-mass", "--diag-every"};
        if (find(begin(options), end(options), option) == end(options)) {
            throw invalid_argument("Unknown option: " + option);
        }
        if (++i >= argc) {
            throw invalid_argument("Missing value for " + option);
        }
        string value = argv[i];
        if (option == "--output") {
            output_path = value;
            if (output_path.empty()) {
                throw invalid_argument("Output path must not be empty");
            }
        } else if (option == "--input") {
            input_path = value;
            if (input_path.empty()) {
                throw invalid_argument("Input path must not be empty");
            }
        } else if (option == "--preset") {
            preset = value;
            preset_given = true;
            if (preset != "default" && preset != "solar-system") {
                throw invalid_argument("Unknown preset: " + preset);
            }
        } else if (option == "--gravity") {
            gravity = value;
            if (gravity != "direct" && gravity != "barnes-hut") {
                throw invalid_argument("Unknown gravity method: " + gravity);
            }
        } else if (option == "--collisions") {
            if (value == "bounce") {
                collisions = CollisionMode::Bounce;
            } else if (value == "merge") {
                collisions = CollisionMode::Merge;
            } else if (value == "none") {
                collisions = CollisionMode::None;
            } else if (value == "sinks") {
                collisions = CollisionMode::Sinks;
            } else if (value == "fragment") {
                collisions = CollisionMode::Fragment;
            } else {
                throw invalid_argument("Unknown collision mode: " + value);
            }
        } else if (option == "--steps") {
            steps = positive_integer(value);
        } else if (option == "--particles") {
            particles = positive_integer(value);
        } else if (option == "--e") {
            e = valid_restitution(value);
        } else if (option == "--theta") {
            theta = valid_theta(value);
        } else if (option == "--density") {
            density = positive_number(value, "Density");
        } else if (option == "--light-speed") {
            light_speed = positive_number(value, "Speed of light");
        } else if (option == "--dt") {
            dt = positive_number(value, "Time step");
        } else if (option == "--softening") {
            eps = finite_number(value, "Softening");
            if (eps < 0.0) {
                throw invalid_argument("Softening must not be negative: " + value);
            }
        } else if (option == "--seed") {
            seed = seed_value(value);
            has_seed = true;
        } else if (option == "--fragments"){
            fragments = finite_number(value, "Fragments");
            if(fragments < 2){
                throw invalid_argument("Number of fragments must be at least 2");
            }
        } else if (option == "--frag-threshold"){
            frag_threshold = positive_number(value, "Fragment Threshold");
        } else if (option == "--frag-efficiency"){
            frag_efficiency = finite_number(value, "Fragment Efficiency");
            if(frag_efficiency > 1.0 || frag_efficiency <= 0.0){
                throw invalid_argument("Fragment efficiency must be greater than 0 and less than or equal to 1");
            }
        } else if (option == "--max-bodies"){
            max_bodies = positive_integer(value);
        } else if (option == "--diag-every"){
            diag_every = positive_integer(value);
        } else if (option == "--frag-min-mass"){
            frag_min_mass = finite_number(value, "Fragment minimum mass");
            if(frag_min_mass < 0.0){
                throw invalid_argument("Fragment minimum mass must not be negative: " + value);
            }
        } else {
            sample_every = positive_integer(value);
        }
    }
    if (!input_path.empty() && preset_given) {
        throw invalid_argument("Use either --input or --preset, not both");
    }

    vector<Body> bodies;
    if (!input_path.empty()) {
        bodies = read_initial_conditions(input_path, density);
    } else if (preset == "solar-system") {
        bodies = solar_system();
        center_of_mass_frame(bodies);
    } else {
        if (!has_seed) {
            random_device rd;
            seed = rd();
        }
        cout << "Seed: " << seed << endl;
        bodies = random_particles(particles, seed, density);
        center_of_mass_frame(bodies);
    }

    if (collisions == CollisionMode::Bounce || collisions == CollisionMode::Merge || collisions == CollisionMode::Fragment) {
        for (const Body& body : bodies) {
            if (body.mass <= 0.0) {
                throw invalid_argument("Massless bodies need --collisions sinks or none");
            }
        }
    }

    int capacity = (int)bodies.size();
    if (collisions == CollisionMode::Fragment) {
        capacity = max_bodies > 0 ? max_bodies : 4 * (int)bodies.size();
        if (capacity < (int)bodies.size()) {
            throw invalid_argument("--max-bodies is smaller than the number of bodies");
        }
    }

    ofstream output;
    BinaryTrajectoryWriter binary;
    bool binary_output = ends_with(output_path, ".nbody");
    if (binary_output) {
        binary.open(output_path, capacity);
    } else if (!output_path.empty()) {
        output.open(output_path);
        if (!output) {
            throw runtime_error("Cannot open output file: " + output_path);
        }
        output << setprecision(17) << "step,time,id,mass,radius,x,y,z,type\n";
    }
    auto record = [&](int step) {
        if (binary_output) {
            binary.write(bodies, step);
        } else if (output.is_open()) {
            write_frame(output, bodies, step);
        }
    };

    BarnesHut barnes_hut(theta);
    CollisionSolver solver;
    FragmentParams frag_params;
    frag_params.pieces = fragments;
    frag_params.threshold = frag_threshold;
    frag_params.efficiency = frag_efficiency;
    frag_params.min_mass = frag_min_mass;
    solver.configure_fragmentation(frag_params, (int)bodies.size(), capacity, seed);

    compute_forces(bodies, gravity, barnes_hut);
    Diagnostics start;
    if (diag_every > 0) {
        start = measure(bodies);
    }
    record(0);
    for(int step = 0; step < steps; step++){
        kick(bodies, 0.5 * dt);
        drift(bodies, dt);
        compute_forces(bodies, gravity, barnes_hut);
        kick(bodies, 0.5 * dt);

        solver.collide(bodies, collisions, e);
        if (!solver.last_contacts().empty()) {
            compute_forces(bodies, gravity, barnes_hut);
        }

        if ((step + 1) % sample_every == 0 || step == steps - 1) {
            record(step + 1);
        }

        if (diag_every > 0 && ((step + 1) % diag_every == 0 || step == steps - 1)) {
            Diagnostics now = measure(bodies);
            cout << "Step " << step + 1
                << "  E=" << now.total()
                << "  dE/E0=" << (now.total() - start.total()) / fabs(start.total())
                << "  |P|=" << sqrt(now.px*now.px + now.py*now.py + now.pz*now.pz)
                << "  |L|=" << sqrt(now.lx*now.lx + now.ly*now.ly + now.lz*now.lz)
                << '\n';
        }

        if (step % 100 == 0) {
            cout << "Step: " << step << " (" << bodies.size() << " bodies)" << endl;
            cout << "Body " << bodies[0].id << " X: " << bodies[0].x << ", Y: " << bodies[0].y
                 << ", Z: " << bodies[0].z << endl;
        }
    }
    if (binary_output) {
        binary.close();
    } else if (output.is_open()) {
        output.flush();
        if (!output) {
            throw runtime_error("Failed to flush trajectory: " + output_path);
        }
    }
    return 0;
}

int main(int argc, char* argv[]) {
    try {
        return run(argc, argv);
    } catch (const exception& error) {
        cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
