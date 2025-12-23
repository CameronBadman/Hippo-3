use hippocampus::WitnessComplex;
use instant_distance::{Builder, Search};
use rand::Rng;
use std::time::Instant;
use std::env;

#[derive(Clone)]
struct Vector(Vec<f32>);

impl instant_distance::Point for Vector {
    fn distance(&self, other: &Self) -> f32 {
        self.0
            .iter()
            .zip(other.0.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f32>()
            .sqrt()
    }
}

struct BenchConfig {
    num_points: usize,
    dimensions: usize,
    num_probes: usize,
    k_witnesses: usize,
    num_queries: usize,
    search_k: usize,
    num_clusters: usize,
    run_hnsw: bool,
    data_type: DataType,
}

#[derive(Clone, Copy)]
enum DataType {
    Clustered,
    Uniform,
    Both,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    
    if args.len() < 2 || args[1] == "--help" || args[1] == "-h" {
        print_usage();
        return;
    }

    let config = parse_args(&args);
    
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║           HIPPOCAMPUS SCALABILITY BENCHMARK                  ║");
    println!("╠══════════════════════════════════════════════════════════════╣");
    println!("║ Points:     {:>10}                                       ║", format_number(config.num_points));
    println!("║ Dimensions: {:>10}                                       ║", config.dimensions);
    println!("║ Probes:     {:>10}                                       ║", format_number(config.num_probes));
    println!("║ K-witnesses:{:>10}                                       ║", config.k_witnesses);
    println!("║ Queries:    {:>10}                                       ║", config.num_queries);
    println!("║ Search K:   {:>10}                                       ║", config.search_k);
    println!("║ Clusters:   {:>10}                                       ║", config.num_clusters);
    println!("║ HNSW:       {:>10}                                       ║", if config.run_hnsw { "enabled" } else { "disabled" });
    println!("╚══════════════════════════════════════════════════════════════╝");
    println!();

    let mut rng = rand::thread_rng();

    let centroids: Vec<Vec<f32>> = (0..config.num_clusters)
        .map(|_| generate_random_vector(&mut rng, config.dimensions))
        .collect();

    match config.data_type {
        DataType::Clustered => {
            println!("=== CLUSTERED DATA ===\n");
            run_benchmark(&config, &centroids, true);
        }
        DataType::Uniform => {
            println!("=== UNIFORM RANDOM DATA ===\n");
            run_benchmark(&config, &centroids, false);
        }
        DataType::Both => {
            println!("=== CLUSTERED DATA ===\n");
            run_benchmark(&config, &centroids, true);
            println!("\n=== UNIFORM RANDOM DATA ===\n");
            run_benchmark(&config, &centroids, false);
        }
    }
}

fn run_benchmark(config: &BenchConfig, centroids: &[Vec<f32>], clustered: bool) {
    let mut rng = rand::thread_rng();

    println!("Generating {} points...", format_number(config.num_points));
    let gen_start = Instant::now();
    let points: Vec<Vec<f32>> = if clustered {
        (0..config.num_points)
            .map(|i| generate_clustered_vector(&mut rng, &centroids[i % centroids.len()], 0.1))
            .collect()
    } else {
        (0..config.num_points)
            .map(|_| generate_random_vector(&mut rng, config.dimensions))
            .collect()
    };
    println!("  Generated in {:.2?}", gen_start.elapsed());

    let queries: Vec<Vec<f32>> = if clustered {
        (0..config.num_queries)
            .map(|i| generate_clustered_vector(&mut rng, &centroids[i % centroids.len()], 0.1))
            .collect()
    } else {
        (0..config.num_queries)
            .map(|_| generate_random_vector(&mut rng, config.dimensions))
            .collect()
    };

    println!();
    run_hippocampus(config, &points, &queries, centroids, clustered);

    if config.run_hnsw {
        println!();
        run_hnsw(config, &points, &queries);
    }
}

fn run_hippocampus(
    config: &BenchConfig,
    points: &[Vec<f32>],
    queries: &[Vec<f32>],
    centroids: &[Vec<f32>],
    clustered: bool,
) {
    println!("── HIPPOCAMPUS ──");

    let mut index = WitnessComplex::new(
        config.dimensions,
        config.k_witnesses,
        config.num_probes,
        200,
    );

    let mut rng = rand::thread_rng();
    println!("  Generating probe samples...");
    let sample_vectors: Vec<Vec<f32>> = if clustered {
        (0..config.num_probes)
            .map(|i| generate_clustered_vector(&mut rng, &centroids[i % centroids.len()], 0.1))
            .collect()
    } else {
        (0..config.num_probes)
            .map(|_| generate_random_vector(&mut rng, config.dimensions))
            .collect()
    };

    println!("  Sampling probes (farthest-point)...");
    let probe_start = Instant::now();
    index.sample_probes(&sample_vectors);
    let probe_time = probe_start.elapsed();
    println!("    Probe sampling: {:.2?}", probe_time);

    println!("  Inserting {} points...", format_number(points.len()));
    let insert_start = Instant::now();
    let mut last_report = Instant::now();
    for (i, point) in points.iter().enumerate() {
        index.insert(point.clone());
        if last_report.elapsed().as_secs() >= 5 {
            let pct = (i + 1) as f64 / points.len() as f64 * 100.0;
            let elapsed = insert_start.elapsed().as_secs_f64();
            let rate = (i + 1) as f64 / elapsed;
            let remaining = (points.len() - i - 1) as f64 / rate;
            println!(
                "    Progress: {:.1}% ({}/{}), {:.0} pts/sec, ETA: {:.0}s",
                pct,
                format_number(i + 1),
                format_number(points.len()),
                rate,
                remaining
            );
            last_report = Instant::now();
        }
    }
    let insert_time = insert_start.elapsed();
    let avg_insert = insert_time.as_secs_f64() * 1000.0 / points.len() as f64;
    println!("    Insert time: {:.2?} ({:.3}ms avg)", insert_time, avg_insert);

    println!("  Running {} searches...", config.num_queries);
    let search_start = Instant::now();
    let mut total_checked = 0usize;
    let mut total_pruned = 0usize;

    for query in queries {
        let (_, checked, _, pruned) = index.search_with_stats(query, config.search_k);
        total_checked += checked;
        total_pruned += pruned;
    }
    let search_time = search_start.elapsed();
    let avg_search = search_time.as_secs_f64() * 1000.0 / queries.len() as f64;
    let prune_pct = 100.0 * total_pruned as f64 / (queries.len() * points.len()) as f64;
    let avg_checked = total_checked / queries.len();

    println!("    Search time: {:.2?} ({:.3}ms avg)", search_time, avg_search);
    println!("    Pruning: {:.1}% ({} points checked avg)", prune_pct, format_number(avg_checked));

    println!("  Verifying recall...");
    let mut recall_sum = 0.0;
    let verify_count = queries.len().min(20);
    for query in queries.iter().take(verify_count) {
        let results = index.search(query, config.search_k);
        let brute = index.brute_force_search(query, config.search_k);
        let result_ids: std::collections::HashSet<usize> = results.iter().map(|(id, _)| *id).collect();
        let bf_ids: std::collections::HashSet<usize> = brute.iter().map(|(id, _)| *id).collect();
        recall_sum += result_ids.intersection(&bf_ids).count() as f64 / config.search_k as f64;
    }
    let recall = recall_sum / verify_count as f64 * 100.0;
    println!("    Recall: {:.1}%", recall);

    let point_mem = points.len() * (config.dimensions * 4 + config.k_witnesses * 8 + 32);
    let probe_mem = config.num_probes * (config.dimensions * 4 + 64);
    let total_mem = point_mem + probe_mem;
    println!("    Est. memory: {}", format_bytes(total_mem));

    println!();
    println!("  ┌─────────────────────────────────────┐");
    println!("  │ SUMMARY                             │");
    println!("  ├─────────────────────────────────────┤");
    println!("  │ Build:  {:>12}                │", format_duration(probe_time + insert_time));
    println!("  │ Insert: {:>12}/pt             │", format!("{:.3}ms", avg_insert));
    println!("  │ Search: {:>12}/query          │", format!("{:.3}ms", avg_search));
    println!("  │ Recall: {:>12}                │", format!("{:.1}%", recall));
    println!("  │ Pruned: {:>12}                │", format!("{:.1}%", prune_pct));
    println!("  └─────────────────────────────────────┘");
}

fn run_hnsw(config: &BenchConfig, points: &[Vec<f32>], queries: &[Vec<f32>]) {
    println!("── HNSW (instant-distance) ──");

    println!("  Building index...");
    let hnsw_points: Vec<Vector> = points.iter().map(|p| Vector(p.clone())).collect();
    let values: Vec<usize> = (0..points.len()).collect();

    let build_start = Instant::now();
    let hnsw = Builder::default().build(hnsw_points, values);
    let build_time = build_start.elapsed();
    let avg_insert = build_time.as_secs_f64() * 1000.0 / points.len() as f64;
    println!("    Build time: {:.2?} ({:.3}ms avg)", build_time, avg_insert);

    println!("  Running {} searches...", config.num_queries);
    let search_start = Instant::now();
    let mut search = Search::default();
    for query in queries {
        let q = Vector(query.clone());
        for _ in hnsw.search(&q, &mut search).take(config.search_k) {}
    }
    let search_time = search_start.elapsed();
    let avg_search = search_time.as_secs_f64() * 1000.0 / queries.len() as f64;
    println!("    Search time: {:.2?} ({:.3}ms avg)", search_time, avg_search);

    println!("  Verifying recall...");
    let mut recall_sum = 0.0;
    let verify_count = queries.len().min(20);
    for query in queries.iter().take(verify_count) {
        let q = Vector(query.clone());
        let mut search = Search::default();
        let hnsw_results: Vec<usize> = hnsw
            .search(&q, &mut search)
            .take(config.search_k)
            .map(|item| *item.value)
            .collect();

        let mut brute_dists: Vec<(usize, f32)> = points
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let d: f32 = p.iter().zip(query.iter()).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
                (i, d)
            })
            .collect();
        brute_dists.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        let bf_ids: std::collections::HashSet<usize> = brute_dists.iter().take(config.search_k).map(|(id, _)| *id).collect();
        let hnsw_ids: std::collections::HashSet<usize> = hnsw_results.into_iter().collect();

        recall_sum += hnsw_ids.intersection(&bf_ids).count() as f64 / config.search_k as f64;
    }
    let recall = recall_sum / verify_count as f64 * 100.0;
    println!("    Recall: {:.1}%", recall);

    println!();
    println!("  ┌─────────────────────────────────────┐");
    println!("  │ SUMMARY                             │");
    println!("  ├─────────────────────────────────────┤");
    println!("  │ Build:  {:>12}                │", format_duration(build_time));
    println!("  │ Insert: {:>12}/pt             │", format!("{:.3}ms", avg_insert));
    println!("  │ Search: {:>12}/query          │", format!("{:.3}ms", avg_search));
    println!("  │ Recall: {:>12}                │", format!("{:.1}%", recall));
    println!("  └─────────────────────────────────────┘");
}

fn generate_random_vector(rng: &mut impl Rng, dim: usize) -> Vec<f32> {
    (0..dim).map(|_| rng.gen::<f32>()).collect()
}

fn generate_clustered_vector(rng: &mut impl Rng, centroid: &[f32], std_dev: f32) -> Vec<f32> {
    centroid
        .iter()
        .map(|&c| c + rng.gen_range(-std_dev..std_dev))
        .collect()
}

fn format_number(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn format_bytes(bytes: usize) -> String {
    if bytes >= 1_073_741_824 {
        format!("{:.2} GB", bytes as f64 / 1_073_741_824.0)
    } else if bytes >= 1_048_576 {
        format!("{:.2} MB", bytes as f64 / 1_048_576.0)
    } else if bytes >= 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{} B", bytes)
    }
}

fn format_duration(d: std::time::Duration) -> String {
    let secs = d.as_secs_f64();
    if secs >= 60.0 {
        format!("{:.1}m", secs / 60.0)
    } else if secs >= 1.0 {
        format!("{:.2}s", secs)
    } else {
        format!("{:.1}ms", secs * 1000.0)
    }
}

fn parse_args(args: &[String]) -> BenchConfig {
    let mut config = BenchConfig {
        num_points: 100_000,
        dimensions: 512,
        num_probes: 0,
        k_witnesses: 5,
        num_queries: 100,
        search_k: 10,
        num_clusters: 50,
        run_hnsw: false,
        data_type: DataType::Both,
    };

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-n" | "--points" => {
                i += 1;
                config.num_points = parse_size(&args[i]);
            }
            "-d" | "--dims" => {
                i += 1;
                config.dimensions = args[i].parse().unwrap();
            }
            "-p" | "--probes" => {
                i += 1;
                config.num_probes = parse_size(&args[i]);
            }
            "-k" | "--k-witnesses" => {
                i += 1;
                config.k_witnesses = args[i].parse().unwrap();
            }
            "-q" | "--queries" => {
                i += 1;
                config.num_queries = args[i].parse().unwrap();
            }
            "-s" | "--search-k" => {
                i += 1;
                config.search_k = args[i].parse().unwrap();
            }
            "-c" | "--clusters" => {
                i += 1;
                config.num_clusters = args[i].parse().unwrap();
            }
            "--hnsw" => {
                config.run_hnsw = true;
            }
            "--clustered" => {
                config.data_type = DataType::Clustered;
            }
            "--uniform" => {
                config.data_type = DataType::Uniform;
            }
            _ => {}
        }
        i += 1;
    }

    if config.num_probes == 0 {
        config.num_probes = ((config.num_points as f64).sqrt() * 3.0).min(5000.0) as usize;
        config.num_probes = config.num_probes.max(100);
    }

    config
}

fn parse_size(s: &str) -> usize {
    let s = s.to_lowercase();
    if s.ends_with('m') {
        let num: f64 = s[..s.len()-1].parse().unwrap();
        (num * 1_000_000.0) as usize
    } else if s.ends_with('k') {
        let num: f64 = s[..s.len()-1].parse().unwrap();
        (num * 1_000.0) as usize
    } else {
        s.parse().unwrap()
    }
}

fn print_usage() {
    println!("HIPPOCAMPUS SCALABILITY BENCHMARK");
    println!();
    println!("USAGE:");
    println!("    cargo run --release --bin benchmark -- [OPTIONS]");
    println!();
    println!("OPTIONS:");
    println!("    -n, --points <N>       Number of points (default: 100K)");
    println!("                           Supports K/M suffix: 100k, 1m, 500K");
    println!("    -d, --dims <N>         Vector dimensions (default: 512)");
    println!("    -p, --probes <N>       Number of probes (default: 1000)");
    println!("    -k, --k-witnesses <N>  Witnesses per point (default: 5)");
    println!("    -q, --queries <N>      Number of search queries (default: 100)");
    println!("    -s, --search-k <N>     Results per search (default: 10)");
    println!("    -c, --clusters <N>     Number of clusters (default: 50)");
    println!("    --hnsw                 Also run HNSW comparison");
    println!("    --clustered            Only test clustered data");
    println!("    --uniform              Only test uniform random data");
    println!("    -h, --help             Show this help");
    println!();
    println!("EXAMPLES:");
    println!("    # Quick test with 10K points");
    println!("    cargo run --release --bin benchmark -- -n 10k");
    println!();
    println!("    # Full scale test with 1M points");
    println!("    cargo run --release --bin benchmark -- -n 1m -p 10000");
    println!();
    println!("    # Compare with HNSW at 100K points");
    println!("    cargo run --release --bin benchmark -- -n 100k --hnsw");
    println!();
    println!("    # Test only clustered data with custom dimensions");
    println!("    cargo run --release --bin benchmark -- -n 500k -d 768 --clustered");
    println!();
    println!("RECOMMENDED PROBE COUNTS:");
    println!("    10K points   -> 500-1000 probes");
    println!("    100K points  -> 1000-3000 probes");
    println!("    1M points    -> 5000-10000 probes");
    println!("    10M points   -> 10000-30000 probes");
}
