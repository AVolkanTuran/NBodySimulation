// Parallel-performance benchmarks for the simulator's kernels: where the time of a step
// goes, how each part scales with threads, how fast the collision modes (including
// fragmentation) are, and which OpenMP loop schedule suits the Barnes-Hut tree walk.
//
// Prints CSV rows to stdout:
//
//     benchmark,config,metric,value,unit
//
// Usage: bench_parallel [--mode phases|schedules|collisions] [--input bodies.csv]
//                       [--name LABEL] [--theta 0.5] [--direct-max N]
//                       [--pieces K] [--threshold X] [--efficiency X] [N ...]
//
//   --mode phases      (default) tree build, tree walk, full Barnes-Hut and direct
//                      gravity, kick + drift, diagnostics and the collision modes
//   --mode schedules   the tree walk under eight different loop schedules
//   --mode collisions  only the collision modes: bounce, merge, fragment, sinks
//   --input FILE       benchmark a CSV of initial conditions (for example one written by
//                      a script in scenarios/) instead of the random cloud; --name labels it
//   N ...              sizes of the random cloud when there is no --input (default 20000)
//   --direct-max N     skip direct gravity and diagnostics (both O(N^2)) above N bodies
//   --pieces/--threshold/--efficiency   the fragmentation settings (simulator defaults)
//
// Thread count comes from OMP_NUM_THREADS. Normally run through the scripts in
// benchmarks/ (bench_threads.py, bench_schedules.py, bench_fragmentation.py).

// Reuse the simulator's code directly, renaming its main() so this file can have its own.
#define main nbody_simulation_main
#include "../nbody_simulation.cpp"
#undef main

#include <chrono>
#include <cstdio>
#include <functional>
#include <omp.h>

namespace {

const uint32_t SEED = 12345;

volatile double sink = 0.0;  // keeps the compiler from deleting results nobody reads

// Median wall time of `kernel` in milliseconds. `reset` runs before each repetition and
// is not timed. Repeats until at least ~0.5 s has been measured (min 5, max 200 runs).
double median_ms(const function<void()>& reset, const function<void()>& kernel) {
    reset();
    kernel();  // warm-up: thread pool start-up, page faults, caches
    vector<double> times;
    double total = 0.0;
    while (times.size() < 5 || (total < 500.0 && times.size() < 200)) {
        reset();
        auto start = chrono::steady_clock::now();
        kernel();
        double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
        times.push_back(ms);
        total += ms;
    }
    sort(times.begin(), times.end());
    return times[times.size() / 2];
}

void row(const string& benchmark, const string& config, const char* metric,
         double value, const char* unit) {
    printf("%s,%s,%s,%.6g,%s\n", benchmark.c_str(), config.c_str(), metric, value, unit);
    fflush(stdout);
}

struct Workload {
    string name;
    vector<Body> bodies;
};

string label(const Workload& w) {
    return w.name + " N=" + to_string(w.bodies.size());
}

// ---------------------------------------------------------------------------
// The Barnes-Hut tree walk under different loop schedules. Each function is the same loop
// as BarnesHut::calc_acc (one accumulate() call per body) with its own schedule clause.
// The pragmas are written out by hand because a schedule cannot be a run-time argument
// in OpenMP 2.0 (Visual C++). "dynamic-64" is what the simulator itself uses.
// Names contain no commas, so the CSV output stays valid.
// ---------------------------------------------------------------------------

using Walk = void (*)(const BarnesHut&, vector<Body>&);

void walk_static(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_static_64(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(static, 64)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_dynamic_1(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_dynamic_16(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(dynamic, 16)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_dynamic_64(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_dynamic_256(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(dynamic, 256)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_guided(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(guided)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

void walk_guided_64(const BarnesHut& tree, vector<Body>& bodies) {
    int N = (int)bodies.size();
    #pragma omp parallel for schedule(guided, 64)
    for (int i = 0; i < N; i++) tree.walk_tree(bodies, i);
}

struct Schedule {
    const char* name;
    Walk run;
};

const Schedule SCHEDULES[] = {
    {"static", walk_static},         {"static-64", walk_static_64},
    {"dynamic-1", walk_dynamic_1},   {"dynamic-16", walk_dynamic_16},
    {"dynamic-64", walk_dynamic_64}, {"dynamic-256", walk_dynamic_256},
    {"guided", walk_guided},         {"guided-64", walk_guided_64},
};

void run_schedules(const Workload& w, double theta) {
    vector<Body> bodies = w.bodies;
    BarnesHut tree(theta);
    tree.build_tree(bodies);  // built once: only the walk is timed, on the same tree
    for (const Schedule& schedule : SCHEDULES) {
        double ms = median_ms([]() {}, [&]() { schedule.run(tree, bodies); });
        row("tree_walk_schedule", label(w) + " schedule=" + schedule.name, "time", ms, "ms");
    }
}

// ---------------------------------------------------------------------------
// Collision modes, timed on the first step of the workload. Every repetition starts from
// the same bodies, since a collision step changes them.
// ---------------------------------------------------------------------------

void run_collisions(const Workload& w, const FragmentParams& params) {
    const vector<Body>& initial = w.bodies;
    const int N = (int)initial.size();
    bool massless = false, has_hole = false;
    for (const Body& body : initial) {
        massless = massless || body.mass <= 0.0;
        has_hole = has_hole || body.type == BLACK_HOLE;
    }

    vector<Body> bodies;
    CollisionSolver solver;
    const int capacity = 5 * N;
    auto reset = [&]() {
        bodies = initial;
        solver.configure_fragmentation(params, N, capacity, SEED);
    };

    struct Case {
        const char* name;
        CollisionMode mode;
        bool needs_mass;  // bounce/merge/fragment divide by mass
        bool needs_hole;  // sinks only does something with a black hole
    };
    const Case cases[] = {
        {"bounce", CollisionMode::Bounce, true, false},
        {"merge", CollisionMode::Merge, true, false},
        {"fragment", CollisionMode::Fragment, true, false},
        {"sinks", CollisionMode::Sinks, false, true},
    };
    for (const Case& c : cases) {
        if ((c.needs_mass && massless) || (c.needs_hole && !has_hole)) {
            continue;
        }
        double ms = median_ms(reset, [&]() { solver.collide(bodies, c.mode, 1.0); });
        string name = string("collisions_") + c.name;
        row(name, label(w), "time", ms, "ms");
        // State after the last repetition: how many pairs touched, and how many bodies
        // there are now (more for fragment, fewer for merge and sinks).
        row(name, label(w), "contacts", (double)solver.last_contacts().size(), "pairs");
        row(name, label(w), "bodies_after", (double)bodies.size(), "bodies");
    }
}

// ---------------------------------------------------------------------------
// One simulation step, phase by phase
// ---------------------------------------------------------------------------

void run_phases(const Workload& w, double theta, int direct_max, const FragmentParams& params) {
    const vector<Body>& initial = w.bodies;
    const int N = (int)initial.size();
    vector<Body> bodies;
    auto reset = [&]() { bodies = initial; };
    BarnesHut tree(theta);

    row("tree_build", label(w), "time",
        median_ms(reset, [&]() { tree.build_tree(bodies); }), "ms");

    reset();
    tree.build_tree(bodies);
    row("tree_walk", label(w), "time",
        median_ms([]() {}, [&]() { walk_dynamic_64(tree, bodies); }), "ms");

    row("gravity_barnes_hut", label(w), "time",
        median_ms(reset, [&]() { tree.calc_acc(bodies); }), "ms");

    if (N <= direct_max) {
        row("gravity_direct", label(w), "time",
            median_ms(reset, [&]() { calc_acc_direct(bodies); }), "ms");
        row("diagnostics", label(w), "time",
            median_ms(reset, [&]() { sink = measure(bodies).total(); }), "ms");
    }

    row("kick_drift", label(w), "time",
        median_ms(reset, [&]() { kick(bodies, 0.5 * dt); drift(bodies, dt); }), "ms");

    run_collisions(w, params);
}

}  // namespace

int main(int argc, char* argv[]) {
    try {
        string mode = "phases", input, name = "input";
        int direct_max = 20000;
        double theta = 0.5;
        FragmentParams params;
        vector<int> sizes;
        for (int i = 1; i < argc; i++) {
            string option = argv[i];
            bool has_value = i + 1 < argc;
            if (option == "--mode" && has_value) {
                mode = argv[++i];
            } else if (option == "--input" && has_value) {
                input = argv[++i];
            } else if (option == "--name" && has_value) {
                name = argv[++i];
            } else if (option == "--theta" && has_value) {
                theta = valid_theta(argv[++i]);
            } else if (option == "--direct-max" && has_value) {
                direct_max = positive_integer(argv[++i]);
            } else if (option == "--pieces" && has_value) {
                params.pieces = positive_integer(argv[++i]);
            } else if (option == "--threshold" && has_value) {
                params.threshold = positive_number(argv[++i], "Threshold");
            } else if (option == "--efficiency" && has_value) {
                params.efficiency = positive_number(argv[++i], "Efficiency");
            } else {
                sizes.push_back(positive_integer(option));
            }
        }
        if (mode != "phases" && mode != "schedules" && mode != "collisions") {
            throw invalid_argument("--mode must be phases, schedules or collisions");
        }
        if (params.pieces < 2) {
            throw invalid_argument("--pieces must be at least 2");
        }

        vector<Workload> workloads;
        if (!input.empty()) {
            workloads.push_back({name, read_initial_conditions(input, 300.0)});
        } else {
            if (sizes.empty()) {
                sizes = {20000};
            }
            for (int N : sizes) {
                workloads.push_back({"random", random_particles(N, SEED, 300.0)});
            }
        }

        printf("benchmark,config,metric,value,unit\n");
        row("environment", "", "omp_threads", omp_get_max_threads(), "threads");
        for (const Workload& w : workloads) {
            if (mode == "phases") {
                run_phases(w, theta, direct_max, params);
            } else if (mode == "schedules") {
                run_schedules(w, theta);
            } else {
                run_collisions(w, params);
            }
        }
        return 0;
    } catch (const exception& error) {
        fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}
