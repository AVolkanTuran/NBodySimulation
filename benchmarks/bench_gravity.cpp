// Micro-benchmarks for the simulator's physics kernels.
//
// Times one call of each kernel (direct gravity, Barnes-Hut gravity, collisions) on
// the default random preset at several particle counts, and measures Barnes-Hut's
// force error against direct summation. Prints CSV rows to stdout:
//
//     benchmark,config,metric,value,unit
//
// Usage: bench_gravity [N ...]       (default: 1000 5000 20000)
//
// Normally run through benchmarks/run_benchmarks.py, which saves the results.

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
const double THETAS[] = {0.3, 0.5, 0.8};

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

void row(const char* benchmark, const string& config, const char* metric,
         double value, const char* unit) {
    printf("%s,%s,%s,%.6g,%s\n", benchmark, config.c_str(), metric, value, unit);
    fflush(stdout);
}

// RMS of |a_approx - a_exact| divided by RMS of |a_exact|.
double rms_relative_error(const vector<Body>& exact, const vector<Body>& approx) {
    double err = 0.0, norm = 0.0;
    for (size_t i = 0; i < exact.size(); i++) {
        double ex = approx[i].ax - exact[i].ax, ez = approx[i].az - exact[i].az;
        double ey = approx[i].ay - exact[i].ay;
        err += ex * ex + ey * ey + ez * ez;
        norm += exact[i].ax * exact[i].ax + exact[i].ay * exact[i].ay + exact[i].az * exact[i].az;
    }
    return sqrt(err / norm);
}

}  // namespace

int main(int argc, char* argv[]) {
    vector<int> sizes;
    for (int i = 1; i < argc; i++) {
        sizes.push_back(positive_integer(argv[i]));
    }
    if (sizes.empty()) {
        sizes = {1000, 5000, 20000};
    }

    printf("benchmark,config,metric,value,unit\n");
    row("environment", "", "omp_threads", omp_get_max_threads(), "threads");

    for (int N : sizes) {
        const vector<Body> initial = random_particles(N, SEED, 300.0);
        vector<Body> bodies;
        auto reset = [&]() { bodies = initial; };
        string n = "N=" + to_string(N);

        vector<Body> exact = initial;
        calc_acc_direct(exact);

        row("gravity_direct", n, "time", median_ms(reset, [&]() { calc_acc_direct(bodies); }), "ms");

        for (double theta : THETAS) {
            char config[64];
            snprintf(config, sizeof(config), "N=%d theta=%.1f", N, theta);
            BarnesHut tree(theta);
            row("gravity_barnes_hut", config, "time",
                median_ms(reset, [&]() { tree.calc_acc(bodies); }), "ms");

            vector<Body> approx = initial;
            tree.calc_acc(approx);
            row("gravity_barnes_hut", config, "rms_force_error",
                rms_relative_error(exact, approx), "fraction");
        }

        // Collisions on the default preset (sparse). Bodies start overlapping in some
        // places, so reset before every run to time the same amount of work each time.
        CollisionSolver solver;
        row("collisions", n, "time",
            median_ms(reset, [&]() { solver.collide(bodies, CollisionMode::Bounce, 1.0); }), "ms");
        row("collisions", n, "contacts", (double)solver.last_contacts().size(), "pairs");
    }
    return 0;
}
