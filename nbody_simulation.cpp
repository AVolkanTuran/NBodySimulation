#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <random>
#include <algorithm>

using namespace std;

const double G = 1.0;          // Gravitational constant, set to 1 for simplicity, but the real value is 6.67E-11
const double dt = 0.001;       // Time step
const double eps = 0.01;       // Softening parameter

struct Body {
    double mass;
    double radius;
    double x, y;
    double vx, vy;
    double ax, ay;
};

// ---------------------------------------------------------------------------
// Gravity: direct summation, O(N^2)
// ---------------------------------------------------------------------------

void calc_acc_direct(vector<Body>& bodies){

    int N = bodies.size();

    //Calculate pairwise accelerations and add them up. Each iteration only writes to body i,
    //so the outer loop can be split across threads without race conditions.
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < N; i++){
        double xi = bodies[i].x;
        double yi = bodies[i].y;
        double ax = 0.0;
        double ay = 0.0;

        for(int j = 0; j < N; j++){
            if(i == j){
                continue;
            }

            double dx = bodies[j].x - xi;
            double dy = bodies[j].y - yi;

            double rsquared = dx*dx + dy*dy + eps*eps; //eps^2 added for softening
            //The denominator is (rsquared)^3/2. r*sqrt(r) is much faster than pow(r, 1.5).
            double inv_denominator = 1.0 / (rsquared * sqrt(rsquared));

            double factor = G * bodies[j].mass * inv_denominator;
            ax += factor * dx;
            ay += factor * dy;
        }

        bodies[i].ax = ax;
        bodies[i].ay = ay;
    }

}

// ---------------------------------------------------------------------------
// Gravity: Barnes-Hut, O(N log N)
// ---------------------------------------------------------------------------

// A square cell of the quadtree. Internal nodes have 4 children stored consecutively
// starting at `child`. Leaves hold a linked list of bodies (normally just one; more
// only when bodies are so close together that the tree hits MAX_DEPTH).
struct QuadNode {
    double cx, cy, half;   // Center and half-width of the cell
    double mass;           // Total mass inside the cell
    double mx, my;         // Center of mass of the cell
    int child;             // Index of first child, or -1 for a leaf
    int first;             // First body in this leaf, or -1
};

class BarnesHut {
public:
    explicit BarnesHut(double theta) : theta_sq(theta * theta) {}

    void calc_acc(vector<Body>& bodies){
        build(bodies);

        int N = bodies.size();
        #pragma omp parallel for schedule(dynamic, 64)
        for(int i = 0; i < N; i++){
            accumulate(bodies, i);
        }
    }

private:
    static const int MAX_DEPTH = 48;

    double theta_sq;
    vector<QuadNode> nodes;
    vector<int> next_in_leaf;

    int make_node(double cx, double cy, double half){
        QuadNode node = {cx, cy, half, 0.0, 0.0, 0.0, -1, -1};
        nodes.push_back(node);
        return (int)nodes.size() - 1;
    }

    static int quadrant(const QuadNode& node, double x, double y){
        return (x >= node.cx ? 1 : 0) + (y >= node.cy ? 2 : 0);
    }

    void subdivide(int index){
        double half = nodes[index].half / 2;
        double cx = nodes[index].cx;
        double cy = nodes[index].cy;
        //Quadrant order matches quadrant(): 0 = (-,-), 1 = (+,-), 2 = (-,+), 3 = (+,+)
        int child = make_node(cx - half, cy - half, half);
        make_node(cx + half, cy - half, half);
        make_node(cx - half, cy + half, half);
        make_node(cx + half, cy + half, half);
        nodes[index].child = child;
    }

    void insert(const vector<Body>& bodies, int i){
        int index = 0;
        int depth = 0;
        while(true){
            if(nodes[index].child >= 0){
                index = nodes[index].child + quadrant(nodes[index], bodies[i].x, bodies[i].y);
                depth++;
                continue;
            }
            if(nodes[index].first < 0){
                nodes[index].first = i;
                return;
            }
            if(depth >= MAX_DEPTH){
                //Bodies are (nearly) on top of each other: keep them together in this leaf.
                next_in_leaf[i] = nodes[index].first;
                nodes[index].first = i;
                return;
            }
            //Occupied leaf: split it and push the existing body down one level, then retry.
            int existing = nodes[index].first;
            nodes[index].first = -1;
            subdivide(index);
            int target = nodes[index].child + quadrant(nodes[index], bodies[existing].x, bodies[existing].y);
            nodes[target].first = existing;
        }
    }

    void build(const vector<Body>& bodies){
        int N = bodies.size();
        nodes.clear();
        next_in_leaf.assign(N, -1);

        double xmin = bodies[0].x, xmax = bodies[0].x;
        double ymin = bodies[0].y, ymax = bodies[0].y;
        for(const Body& body : bodies){
            xmin = min(xmin, body.x); xmax = max(xmax, body.x);
            ymin = min(ymin, body.y); ymax = max(ymax, body.y);
        }
        double half = max(xmax - xmin, ymax - ymin) * 0.5 * 1.0001 + 1e-12;
        make_node((xmin + xmax) / 2, (ymin + ymax) / 2, half);

        for(int i = 0; i < N; i++){
            insert(bodies, i);
        }

        //Children always have larger indices than their parent, so walking backwards
        //computes every child's mass before its parent needs it.
        for(int index = (int)nodes.size() - 1; index >= 0; index--){
            QuadNode& node = nodes[index];
            double mass = 0.0, mx = 0.0, my = 0.0;
            if(node.child >= 0){
                for(int c = node.child; c < node.child + 4; c++){
                    mass += nodes[c].mass;
                    mx += nodes[c].mass * nodes[c].mx;
                    my += nodes[c].mass * nodes[c].my;
                }
            }
            else{
                for(int j = node.first; j >= 0; j = next_in_leaf[j]){
                    mass += bodies[j].mass;
                    mx += bodies[j].mass * bodies[j].x;
                    my += bodies[j].mass * bodies[j].y;
                }
            }
            node.mass = mass;
            if(mass > 0.0){
                node.mx = mx / mass;
                node.my = my / mass;
            }
        }
    }

    void accumulate(vector<Body>& bodies, int i) const {
        double xi = bodies[i].x;
        double yi = bodies[i].y;
        double ax = 0.0, ay = 0.0;

        //Depth-first traversal. Each step pops 1 node and pushes at most 4,
        //so the stack never needs more than 3 * MAX_DEPTH + 4 entries.
        int stack[3 * MAX_DEPTH + 8];
        int top = 0;
        stack[top++] = 0;

        while(top > 0){
            const QuadNode& node = nodes[stack[--top]];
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
                    double rsquared = dx*dx + dy*dy + eps*eps;
                    double factor = G * bodies[j].mass / (rsquared * sqrt(rsquared));
                    ax += factor * dx;
                    ay += factor * dy;
                }
                continue;
            }

            double dx = node.mx - xi;
            double dy = node.my - yi;
            double dist_sq = dx*dx + dy*dy;
            double size = 2.0 * node.half;
            bool contains_i = fabs(xi - node.cx) <= node.half && fabs(yi - node.cy) <= node.half;

            //Opening criterion: if the cell looks small from here (size / distance < theta),
            //treat the whole cell as one point mass at its center of mass.
            if(!contains_i && size * size < theta_sq * dist_sq){
                double rsquared = dist_sq + eps*eps;
                double factor = G * node.mass / (rsquared * sqrt(rsquared));
                ax += factor * dx;
                ay += factor * dy;
            }
            else{
                for(int c = node.child; c < node.child + 4; c++){
                    stack[top++] = c;
                }
            }
        }

        bodies[i].ax = ax;
        bodies[i].ay = ay;
    }
};

// ---------------------------------------------------------------------------
// Integration
// ---------------------------------------------------------------------------

void advance(vector<Body>& bodies){
    int N = bodies.size();
    #pragma omp parallel for schedule(static)
    for(int i = 0; i < N; i++){
        Body& body = bodies[i];
        body.vx += body.ax * dt;
        body.vy += body.ay * dt;

        body.x += body.vx * dt;
        body.y += body.vy * dt;
    }
}

// ---------------------------------------------------------------------------
// Collisions: spatial hash grid, parallel detection, serial resolution
// ---------------------------------------------------------------------------
//
// Broad phase: bodies are put into square grid cells of width 2 * max_radius, so two
// overlapping bodies are always in the same or adjacent cells. Each body then only
// checks the 9 cells around it instead of every other body, which is roughly O(N).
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

class CollisionSolver {
public:
    void collide(vector<Body>& bodies, double e){
        int N = bodies.size();

        double max_radius = 0.0;
        for(const Body& body : bodies){
            max_radius = max(max_radius, body.radius);
        }
        if(max_radius <= 0.0 || N < 2){
            return;
        }

        build_grid(bodies, 2.0 * max_radius);
        find_contacts(bodies);

        for(const pair<int, int>& contact : contacts){
            resolve(bodies[contact.first], bodies[contact.second], e);
        }
    }

    // The pairs found by the last call to collide() (useful for testing).
    const vector<pair<int, int>>& last_contacts() const {
        return contacts;
    }

private:
    double inv_cell = 0.0;
    size_t mask = 0;
    vector<int64_t> cell_x, cell_y;   // Grid cell of each body
    vector<int> bucket_start;         // Start of each hash bucket in `sorted`
    vector<int> sorted;               // Body indices grouped by bucket
    vector<pair<int, int>> contacts;  // Overlapping pairs found this step

    static int64_t cell_of(double coordinate, double inv_cell){
        //Clamp so that bodies flung very far away can't overflow the integer conversion.
        double c = floor(coordinate * inv_cell);
        c = max(-1e15, min(1e15, c));
        return (int64_t)c;
    }

    size_t bucket(int64_t cx, int64_t cy) const {
        uint64_t h = (uint64_t)cx * 0x9E3779B97F4A7C15ULL ^ (uint64_t)cy * 0xC2B2AE3D27D4EB4FULL;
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
        vector<size_t> body_bucket(N);
        bucket_start.assign(table_size + 1, 0);

        for(int i = 0; i < N; i++){
            cell_x[i] = cell_of(bodies[i].x, inv_cell);
            cell_y[i] = cell_of(bodies[i].y, inv_cell);
            body_bucket[i] = bucket(cell_x[i], cell_y[i]);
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

    void find_contacts(const vector<Body>& bodies){
        int N = bodies.size();
        contacts.clear();

        #pragma omp parallel
        {
            vector<pair<int, int>> local;

            #pragma omp for schedule(dynamic, 64) nowait
            for(int i = 0; i < N; i++){
                for(int64_t ox = -1; ox <= 1; ox++){
                    for(int64_t oy = -1; oy <= 1; oy++){
                        int64_t cx = cell_x[i] + ox;
                        int64_t cy = cell_y[i] + oy;
                        size_t b = bucket(cx, cy);

                        for(int k = bucket_start[b]; k < bucket_start[b + 1]; k++){
                            int j = sorted[k];
                            //j > i records every pair once; the cell check skips bodies
                            //from other cells that happen to share this hash bucket.
                            if(j <= i || cell_x[j] != cx || cell_y[j] != cy){
                                continue;
                            }
                            double dx = bodies[j].x - bodies[i].x;
                            double dy = bodies[j].y - bodies[i].y;
                            double radii_sum = bodies[i].radius + bodies[j].radius;
                            if(dx*dx + dy*dy < radii_sum*radii_sum){
                                local.push_back(make_pair(i, j));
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

    static void resolve(Body& a, Body& b, double e){
        //Recompute the overlap: an earlier collision this step may have moved a or b.
        double dx = b.x - a.x;
        double dy = b.y - a.y;

        double dist_sq = dx*dx + dy*dy;
        double radii_sum = a.radius + b.radius;

        //If the distance squared between two bodies is less than their radii_sum squared,
        //Then there is a collision
        if(dist_sq >= radii_sum*radii_sum){
            return;
        }

        double dist = sqrt(dist_sq);

        //Find the normal vector to the collision (points from a to b)
        double nx, ny;
        if(dist > 1e-12){
            nx = dx / dist;
            ny = dy / dist;
        }
        else{
            // Handle bodies at exactly the same position
            nx = 1.0;
            ny = 0.0;
            dist = 0.0;
        }

        double inv_ma = 1.0 / a.mass;
        double inv_mb = 1.0 / b.mass;
        double inv_reduced_mass = inv_ma + inv_mb;

        double overlap = radii_sum - dist;

        //Push them apart along the normal so they aren't overlapping anymore:
        //a moves backwards (-n), b moves forwards (+n), and lighter bodies move further.
        a.x -= nx * overlap * inv_ma / inv_reduced_mass;
        a.y -= ny * overlap * inv_ma / inv_reduced_mass;

        b.x += nx * overlap * inv_mb / inv_reduced_mass;
        b.y += ny * overlap * inv_mb / inv_reduced_mass;

        //Calculate relative velocity along collision normal
        double rvx = b.vx - a.vx;
        double rvy = b.vy - a.vy;
        double velocity_normal = rvx * nx + rvy * ny;

        //Only apply impulse if bodies are approaching each other
        if(velocity_normal < 0.0){
            double J = -(1.0 + e) * velocity_normal / inv_reduced_mass;

            a.vx -= J * nx * inv_ma;
            a.vy -= J * ny * inv_ma;

            b.vx += J * nx * inv_mb;
            b.vy += J * ny * inv_mb;
        }
    }
};

// ---------------------------------------------------------------------------
// Command line, presets and output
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

double valid_restitution(const string& value) {
    size_t consumed;
    double result = stod(value, &consumed);

    if (consumed != value.size() || !isfinite(result) ||
        result < 0.0 || result > 1.0) {
        throw invalid_argument("Coefficient of restitution must be between 0 and 1: " + value);
    }

    return result;
}

double valid_theta(const string& value) {
    size_t consumed;
    double result = stod(value, &consumed);
    if (consumed != value.size() || !isfinite(result) || result <= 0.0 || result > 2.0) {
        throw invalid_argument("Theta must be greater than 0 and at most 2: " + value);
    }
    return result;
}

void write_frame(ostream& output, const vector<Body>& bodies, int step) {
    for (size_t i = 0; i < bodies.size(); i++) {
        output << step << ',' << step * dt << ',' << i << ','
               << bodies[i].mass << ',' << bodies[i].radius << ','
               << bodies[i].x << ',' << bodies[i].y << '\n';
    }
    if (!output) {
        throw runtime_error("Failed to write trajectory");
    }
}

vector<Body> solar_system() {
    // Masses in solar masses, distances in AU; angles are illustrative, not ephemerides.
    const double masses[] = {1.660e-7, 2.447e-6, 3.003e-6, 3.227e-7,
                             9.545e-4, 2.858e-4, 4.366e-5, 5.151e-5};
    const double distances[] = {0.387, 0.723, 1.0, 1.524, 5.203, 9.537, 19.191, 30.069};
    const double angles[] = {0.0, 1.1, 2.2, 3.3, 4.0, 5.0, 5.7, 0.7};
    const double radii[] = {0.0000163, 0.00004045, 0.000042635, 0.00002266, 0.0004779, 0.0004027, 0.0001708, 0.000165};
    vector<Body> bodies;
    bodies.push_back({1.0, 0.00465047, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0});
    for (size_t i = 0; i < 8; i++) {
        double r = distances[i];
        double c = cos(angles[i]);
        double s = sin(angles[i]);
        // Circular two-body speed for the same softened force used by calc_acc.
        double speed = sqrt(G * (1.0 + masses[i]) * r * r /
                            pow(r * r + eps * eps, 1.5));
        bodies.push_back({masses[i], radii[i], r * c, r * s, -speed * s, speed * c, 0.0, 0.0});
    }

    double total_mass = 0.0, x = 0.0, y = 0.0, vx = 0.0, vy = 0.0;
    for (const Body& body : bodies) {
        total_mass += body.mass;
        x += body.mass * body.x;
        y += body.mass * body.y;
        vx += body.mass * body.vx;
        vy += body.mass * body.vy;
    }
    for (Body& body : bodies) {
        body.x -= x / total_mass;
        body.y -= y / total_mass;
        body.vx -= vx / total_mass;
        body.vy -= vy / total_mass;
    }
    return bodies;
}

vector<Body> random_particles(int N, uint32_t seed) {
    vector<Body> bodies(N);

    //Random number generator
    mt19937 gen(seed);

    //Initial positions: uniform distribution in a square
    uniform_real_distribution<double> position(-10.0, 10.0);

    //Initial velocities: normal distribution
    normal_distribution<double> velocity(0.0, 0.5);

    for (int i = 0; i < N; i++) {
        bodies[i].mass = 0.01;
        bodies[i].radius = 0.02;

        bodies[i].x = position(gen);
        bodies[i].y = position(gen);

        bodies[i].vx = velocity(gen);
        bodies[i].vy = velocity(gen);

        bodies[i].ax = 0.0;
        bodies[i].ay = 0.0;
    }
    return bodies;
}

int run(int argc, char* argv[]) {
    int steps = 10000;
    int sample_every = 10;
    int particles = 1000;
    double e = 1.0;
    double theta = 0.5;
    bool has_seed = false;
    uint32_t seed = 0;
    string output_path;
    string preset = "default";
    string gravity = "direct";
    for (int i = 1; i < argc; i++) {
        string option = argv[i];
        if (option == "--help") {
            cout << "Usage: nbody_simulation [--output trajectory.csv]"
                 << " [--steps 10000] [--sample-every 10]"
                 << " [--preset default|solar-system] [--particles 1000] [--seed N]"
                 << " [--e 1.0] [--gravity direct|barnes-hut] [--theta 0.5]\n";
            return 0;
        }
        if (option != "--output" && option != "--steps" &&
            option != "--sample-every" && option != "--preset" && option != "--e" &&
            option != "--seed" && option != "--particles" && option != "--gravity" &&
            option != "--theta") {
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
        } else if (option == "--preset") {
            preset = value;
            if (preset != "default" && preset != "solar-system") {
                throw invalid_argument("Unknown preset: " + preset);
            }
        } else if (option == "--gravity") {
            gravity = value;
            if (gravity != "direct" && gravity != "barnes-hut") {
                throw invalid_argument("Unknown gravity method: " + gravity);
            }
        } else if (option == "--steps") {
            steps = positive_integer(value);
        } else if (option == "--particles") {
            particles = positive_integer(value);
        } else if (option == "--e") {
            e = valid_restitution(value);
        } else if (option == "--theta") {
            theta = valid_theta(value);
        } else if (option == "--seed") {
            seed = seed_value(value);
            has_seed = true;
        } else {
            sample_every = positive_integer(value);
        }
    }
    ofstream output;
    if (!output_path.empty()) {
        output.open(output_path);
        if (!output) {
            throw runtime_error("Cannot open output file: " + output_path);
        }
        output << setprecision(17) << "step,time,id,mass,radius,x,y\n";
    }
    vector<Body> bodies;
    if (preset == "solar-system") {
        bodies = solar_system();
    } else {
        if (!has_seed) {
            random_device rd;
            seed = rd();
        }
        cout << "Seed: " << seed << endl;
        bodies = random_particles(particles, seed);
    }

    BarnesHut barnes_hut(theta);
    CollisionSolver collisions;

    if (output.is_open()) {
        write_frame(output, bodies, 0);
    }
    for(int step = 0; step < steps; step++){
        if (gravity == "barnes-hut") {
            barnes_hut.calc_acc(bodies);
        } else {
            calc_acc_direct(bodies);
        }
        advance(bodies);
        collisions.collide(bodies, e);

        if (output.is_open() && ((step + 1) % sample_every == 0 || step == steps - 1)) {
            write_frame(output, bodies, step + 1);
        }
        if (step % 100 == 0) {
            cout << "Step: " << step << endl;
            cout << "Body 1 X: " << bodies[0].x << ", Y: " << bodies[0].y << endl;
        }
    }
    if (output.is_open()) {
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
