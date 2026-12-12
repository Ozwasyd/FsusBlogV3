#!/usr/bin/env python3
"""Unified test and benchmark runner for FsusBlogV3 (stdlib only)."""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.support.binaries import bin_path, build_targets, ensure_binaries
from tests.support.pg_cluster import TempPgCluster


def _run(cmd: list[str], *, cwd: pathlib.Path = REPO_ROOT, env: dict[str, str] | None = None, label: str = "") -> int:
    if label:
        print(f"\n==> {label}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd), env=env)
    if res.returncode != 0:
        sys.stderr.write(f"FAILED ({res.returncode}): {' '.join(cmd)}\n")
    return res.returncode


def _has_dir_files(rel: str, pattern: str) -> bool:
    p = REPO_ROOT / rel
    return p.exists() and any(p.glob(pattern))


def _effective_no_lto(args: argparse.Namespace, *, default_fast_link: bool) -> bool:
    if getattr(args, "lto", False) or getattr(args, "clean", False):
        return False
    if getattr(args, "no_lto", False):
        return True
    return default_fast_link


def cmd_static(args: argparse.Namespace) -> int:
    steps: list[tuple[str, list[str]]] = [
        ("Documentation & code parity", [sys.executable, str(REPO_ROOT / "tools" / "check-docs.py")]),
        ("Wire schema & C++ generation parity", [sys.executable, str(REPO_ROOT / "tools" / "generate_wire.py"), "--check"]),
        ("Embedded resources parity", [sys.executable, str(REPO_ROOT / "tools" / "embed_resources.py"), "--check"]),
        ("Web Wasm module parity", [sys.executable, str(REPO_ROOT / "tools" / "generate_web_wasm.py"), "--check"]),
        ("Web PQC Wasm module parity", [sys.executable, str(REPO_ROOT / "tools" / "build_wasm.py"), "--check"]),
        (
            "Test support unit tests",
            [sys.executable, "-m", "unittest", "discover", "-s", "tests/support", "-p", "test_*.py", "-v"],
        ),
    ]
    if getattr(args, "with_web", False):
        steps.append(("Web TypeScript typecheck", ["pnpm", "typecheck"], REPO_ROOT / "web"))

    for item in steps:
        label, cmd = item[0], item[1]
        cwd = item[2] if len(item) > 2 else REPO_ROOT
        rc = _run(cmd, cwd=cwd, label=label)
        if rc != 0:
            return rc
    return 0


def cmd_native(args: argparse.Namespace, *, tier_override: str | None = None, default_fast_link: bool = True) -> int:
    tier = tier_override or getattr(args, "tier", "fast")
    no_lto = _effective_no_lto(args, default_fast_link=default_fast_link)
    junit_dir = pathlib.Path(args.junit) if getattr(args, "junit", None) else None

    if not getattr(args, "no_build", False):
        build_targets(["native-tests"], clean=getattr(args, "clean", False), no_lto=no_lto, jobs=getattr(args, "jobs", None))

    native_bin = bin_path("fsusblog-test-native")
    cmd = [str(native_bin), "--tier", tier]
    for pat in getattr(args, "filter", []) or []:
        cmd.extend(["--filter", pat])
    if getattr(args, "fail_fast", False):
        cmd.append("--fail-fast")
    if getattr(args, "strict_skip", False):
        cmd.append("--strict-skip")
    if getattr(args, "require_h3_interop", False):
        cmd.append("--require-h3-interop")
    if junit_dir is not None:
        cmd.extend(["--junit", str(junit_dir / "native-tests.xml")])
    return _run(cmd, label=f"Native C++23 tests (tier={tier})")


def cmd_pg_int(args: argparse.Namespace, *, tier_override: str | None = None, default_fast_link: bool = True) -> int:
    tier = tier_override or getattr(args, "tier", "fast")
    no_lto = _effective_no_lto(args, default_fast_link=default_fast_link)
    junit_dir = pathlib.Path(args.junit) if getattr(args, "junit", None) else None

    ensure_binaries(
        ["fsusblog-cli", "fsusblog-test-pg"],
        targets=["prod", "pg-tests"],
        no_build=getattr(args, "no_build", False),
        clean=getattr(args, "clean", False),
        no_lto=no_lto,
        jobs=getattr(args, "jobs", None),
        source_roots=[REPO_ROOT / "src", REPO_ROOT / "tests" / "native"],
    )

    use_tcp = not getattr(args, "uds", False)
    with TempPgCluster(prefix="fsus_pgint_", db_name="fsus_pgint", auth_mode="trust") as pg:
        pg.apply_schema()
        dsn = pg.conn_uri(tcp=use_tcp)
        cmd = [str(bin_path("fsusblog-test-pg")), "--tier", tier, "--pg-conn", dsn]
        for pat in getattr(args, "filter", []) or []:
            cmd.extend(["--filter", pat])
        if getattr(args, "fail_fast", False):
            cmd.append("--fail-fast")
        if getattr(args, "strict_skip", False):
            cmd.append("--strict-skip")
        if junit_dir is not None:
            cmd.extend(["--junit", str(junit_dir / "pg-integration.xml")])
        return _run(cmd, label=f"PG 18 native integration tests (tier={tier}, {'TCP' if use_tcp else 'UDS'})")


def cmd_e2e(args: argparse.Namespace, *, tier_override: str | None = None, default_fast_link: bool = True) -> int:
    tier = tier_override or getattr(args, "tier", "fast")
    no_lto = _effective_no_lto(args, default_fast_link=default_fast_link)
    junit_dir = pathlib.Path(args.junit) if getattr(args, "junit", None) else None

    ensure_binaries(
        ["fsusblog-server", "fsusblog-cli", "fsusblog-plugin-worker", "fsusblog-test-pg"],
        targets=["prod", "pg-tests"],
        no_build=getattr(args, "no_build", False),
        clean=getattr(args, "clean", False),
        no_lto=no_lto,
        jobs=getattr(args, "jobs", None),
        source_roots=[REPO_ROOT / "src", REPO_ROOT / "tests" / "native"],
    )

    if not _has_dir_files("tests/e2e", "test_*.py"):
        sys.stderr.write("No E2E test modules found under tests/e2e/\n")
        return 1

    env = os.environ.copy()
    env["FSUSBLOG_TEST_TIER"] = tier
    cmd = [
        sys.executable,
        str(REPO_ROOT / "tests" / "support" / "junit_runner.py"),
        "--start-dir", "tests/e2e",
        "--suite-name", "e2e",
    ]
    for pat in getattr(args, "filter", []) or []:
        cmd.extend(["--filter", pat])
    if getattr(args, "fail_fast", False):
        cmd.append("--fail-fast")
    if getattr(args, "strict_skip", False):
        cmd.append("--strict-skip")
    if junit_dir is not None:
        cmd.extend(["--junit", str(junit_dir / "e2e.xml")])
    return _run(cmd, env=env, label=f"PG 18 E2E suite (tier={tier})")


NATIVE_BENCHMARKS = ("micro", "transport", "http1", "h2-upload", "http3", "h3-udp", "h3-udp-upload", "crc16", "aeds", "sha2", "aead", "worker-queue", "handoff", "handoff-idle", "tls-fairness", "quic", "quic-reorder")
HTTP_BENCHMARKS = ("http-protocols", "mixed-arrivals")
BENCHMARK_SUITES = (*NATIVE_BENCHMARKS, "pg-explain", *HTTP_BENCHMARKS)


def cmd_bench(args: argparse.Namespace) -> int:
    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    for suite in suites:
        if suite not in BENCHMARK_SUITES:
            sys.stderr.write(f"Unknown benchmark suite: {suite!r} (supported: {', '.join(BENCHMARK_SUITES)})\n")
            return 2
    if not suites:
        sys.stderr.write("Select at least one benchmark suite.\n")
        return 2

    # Build once, including for --clean runs comparing multiple native suites.
    native = any(s in NATIVE_BENCHMARKS for s in suites)
    pg = "pg-explain" in suites
    http = any(s in HTTP_BENCHMARKS for s in suites)
    binaries, targets, sources = [], [], [REPO_ROOT / "src"]
    if pg or http:
        targets.append("prod")
        binaries.append("fsusblog-cli")
    if http:
        binaries.extend(["fsusblog-server", "fsusblog-plugin-worker"])
    if native or pg:
        targets.append("bench")
        sources.extend([REPO_ROOT / "tests" / "bench", REPO_ROOT / "tests" / "native" / "harness"])
    if native:
        binaries.append("fsusblog-bench-native")
    if pg:
        binaries.append("fsusblog-bench-pg")
        sources.append(REPO_ROOT / "tests" / "native" / "pg")
    ensure_binaries(
        binaries, targets=targets, no_build=args.no_build, clean=args.clean,
        no_lto=_effective_no_lto(args, default_fast_link=False), jobs=args.jobs, source_roots=sources,
    )

    for suite in suites:
        if suite in NATIVE_BENCHMARKS:
            cmd = [str(bin_path("fsusblog-bench-native"))]
            if suite != "micro":
                cmd.append(f"--{suite}")
            elif getattr(args, "search_compare", False):
                cmd.append("--search-compare")
            rc = _run(cmd, label="Native C++23 microbenchmarks")
            if rc != 0:
                return rc
        elif suite == "pg-explain":
            cmd = [sys.executable, str(REPO_ROOT / "tests" / "bench" / "run_pg_bench.py"), "--no-build"]
            if args.tcp:
                cmd.append("--tcp")
            rc = _run(cmd, label="PostgreSQL 18 EXPLAIN & wire benchmark")
            if rc != 0:
                return rc
        else:
            cmd = [
                sys.executable,
                str(REPO_ROOT / "tests" / "bench" / "run_http_bench.py"),
                "--mode", suite,
                "--no-build",
            ]
            label = "HTTP/1.1 vs HTTP/2 protocol benchmark" if suite == "http-protocols" else "Fixed-arrival mixed workload benchmark"
            rc = _run(cmd, label=label)
            if rc != 0:
                return rc
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    web_dir = REPO_ROOT / "web"
    for label, cmd in (
        ("Web TypeScript typecheck", ["pnpm", "typecheck"]),
        ("Web production Vite build", ["pnpm", "build"]),
        ("Vue SFC artifact contracts", ["pnpm", "check:sfc"]),
    ):
        rc = _run(cmd, cwd=web_dir, label=label)
        if rc != 0:
            return rc
    pw_runner = REPO_ROOT / "tests" / "web" / "run_web_e2e.py"
    if pw_runner.exists() and not getattr(args, "skip_playwright", False):
        cmd = [sys.executable, str(pw_runner)]
        if getattr(args, "no_build", False):
            cmd.append("--no-build")
        if getattr(args, "junit", None):
            cmd.extend(["--junit", str(pathlib.Path(args.junit) / "web-playwright.xml")])
        rc = _run(cmd, label="Web Playwright smoke suite (desktop/mobile x light/dark)")
        if rc != 0:
            return rc
        pilot = REPO_ROOT / "tests" / "web" / "run_article_pilot.py"
        return _run([sys.executable, str(pilot), "--candidate-revision", "HEAD"],
                    label="Public article SFC browser and snapshot checks")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    print("Static checks: check-docs, generate_wire --check, embed_resources --check, tests/support")
    native_bin = bin_path("fsusblog-test-native")
    if not native_bin.exists() and not args.no_build:
        build_targets(["native-tests"], no_lto=True, jobs=args.jobs)
    if native_bin.exists():
        print("\nNative C++23 tests:")
        rc = _run([str(native_bin), "--list", "--tier", args.tier])
        if rc != 0:
            return rc
    pg_bin = bin_path("fsusblog-test-pg")
    if _has_dir_files("tests/native/pg", "*.cpp"):
        if not pg_bin.exists() and not args.no_build:
            build_targets(["pg-tests"], no_lto=True, jobs=args.jobs)
        if pg_bin.exists():
            print("\nPG 18 native integration tests:")
            rc = _run([str(pg_bin), "--list", "--tier", args.tier])
            if rc != 0:
                return rc
    if _has_dir_files("tests/e2e", "test_*.py"):
        print("\nPG 18 E2E modules:")
        for p in sorted((REPO_ROOT / "tests" / "e2e").glob("test_*.py")):
            print(f"  {p.relative_to(REPO_ROOT)}")
    print("\nBenchmark suites: " + ", ".join(BENCHMARK_SUITES))
    return 0


def cmd_aggregate(args: argparse.Namespace, *, mode: str) -> int:
    # mode: "fast", "full", or "ci"
    tier = "full" if mode == "full" else "fast"
    default_fast_link = mode == "fast"
    no_lto = _effective_no_lto(args, default_fast_link=default_fast_link)

    rc = cmd_static(args)
    if rc != 0:
        return rc

    # Build once upfront so subsequent phases reuse fresh binaries without redundant links.
    if not args.no_build:
        targets = ["prod", "native-tests", "pg-tests"]
        if mode in ("full", "ci"):
            targets.append("bench")
        build_targets(targets, clean=args.clean, no_lto=no_lto, portable=args.portable, jobs=args.jobs)

    # Reuse built binaries across all subsequent steps
    run_args = argparse.Namespace(**vars(args))
    run_args.no_build = True
    run_args.clean = False

    rc = cmd_native(run_args, tier_override=tier, default_fast_link=default_fast_link)
    if rc != 0:
        return rc
    rc = cmd_pg_int(run_args, tier_override=tier, default_fast_link=default_fast_link)
    if rc != 0:
        return rc
    if mode in ("full", "ci"):
        bench_args = argparse.Namespace(
            suite="pg-explain",
            tcp=getattr(args, "tcp", False),
            no_build=True,
            clean=False,
            no_lto=no_lto,
            lto=not no_lto,
            jobs=args.jobs,
        )
        rc = cmd_bench(bench_args)
        if rc != 0:
            return rc
    rc = cmd_e2e(run_args, tier_override=tier, default_fast_link=default_fast_link)
    if rc != 0:
        return rc
    return 0


def add_common_build_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--clean", action="store_true", help="Clean build/ before compiling (implies ThinLTO)")
    p.add_argument("--no-build", action="store_true", help="Do not invoke tools/build.py; fail if binaries are missing")
    p.add_argument("--no-lto", action="store_true", help="Disable ThinLTO for faster incremental builds")
    p.add_argument("--lto", action="store_true", help="Force ThinLTO even in local fast mode")
    p.add_argument("-j", "--jobs", type=int, default=None, help="Parallel build jobs")


def add_common_filter_flags(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tier", choices=("fast", "full", "soak", "all"), default="fast", help="Test tier to execute")
    p.add_argument("--filter", action="append", default=[], help="Glob filter (repeatable), e.g. --filter 'http2.*'")
    p.add_argument("--fail-fast", action="store_true", help="Stop on first failing test")
    p.add_argument("--strict-skip", action="store_true", help="Treat skipped tests as failures")
    p.add_argument("--require-h3-interop", action="store_true", help="Fail if external HTTP/3 curl interop is unavailable")
    p.add_argument("--junit", type=str, default=None, help="Directory for JUnit XML test reports")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list", help="List available test suites and cases")
    p_list.add_argument("--tier", choices=("fast", "full", "soak", "all"), default="all")
    p_list.add_argument("--no-build", action="store_true")
    p_list.add_argument("-j", "--jobs", type=int, default=None)

    p_static = sub.add_parser("static", help="Run docs, wire/resource generation parity, and support unit checks")
    p_static.add_argument("--with-web", action="store_true", help="Also run pnpm typecheck in web/")

    p_native = sub.add_parser("native", help="Build and run native C++23 unit & loopback integration tests")
    add_common_build_flags(p_native)
    add_common_filter_flags(p_native)

    p_pg = sub.add_parser("pg-int", help="Run C++ PostgreSQL 18 integration tests against an isolated cluster")
    add_common_build_flags(p_pg)
    add_common_filter_flags(p_pg)
    p_pg.add_argument("--uds", action="store_true", help="Use Unix domain socket instead of loopback TCP")

    p_e2e = sub.add_parser("e2e", help="Run full-stack PostgreSQL 18 E2E suite")
    add_common_build_flags(p_e2e)
    add_common_filter_flags(p_e2e)

    p_bench = sub.add_parser("bench", help="Run standalone performance benchmarks")
    add_common_build_flags(p_bench)
    p_bench.add_argument(
        "--suite",
        default="micro,pg-explain",
        help="Comma-separated suites: " + ",".join(BENCHMARK_SUITES),
    )
    p_bench.add_argument("--tcp", action="store_true", help="Use loopback TCP for PG benchmarks")
    p_bench.add_argument("--search-compare", action="store_true", help="Include 1-vs-4 worker search build comparison in micro bench")

    p_web = sub.add_parser("web", help="Run frontend typecheck, Vite build, and Playwright smoke tests")
    p_web.add_argument("--skip-playwright", action="store_true", help="Only run typecheck and Vite build")
    p_web.add_argument("--no-build", action="store_true", help="Do not rebuild native backend binaries for Playwright")
    p_web.add_argument("--junit", type=str, default=None, help="Directory for JUnit XML test reports")

    for mode, help_txt in (
        ("fast", "Run fast local gate (static + native + pg-int + e2e)"),
        ("full", "Run full regression gate including concurrency & fault-injection suites"),
        ("ci", "Run CI gate with ThinLTO (static + native + pg-int + pg-explain + e2e)"),
    ):
        p_agg = sub.add_parser(mode, help=help_txt)
        add_common_build_flags(p_agg)
        add_common_filter_flags(p_agg)
        p_agg.add_argument("--portable", action="store_true", help="Build with the portable CPU instruction set baseline")
        p_agg.add_argument("--tcp", action="store_true")
        p_agg.add_argument("--with-web", action="store_true")

    return ap


def main() -> int:
    ap = build_parser()
    args = ap.parse_args()
    if args.command == "list":
        return cmd_list(args)
    if args.command == "static":
        return cmd_static(args)
    if args.command == "native":
        return cmd_native(args)
    if args.command == "pg-int":
        return cmd_pg_int(args)
    if args.command == "e2e":
        return cmd_e2e(args)
    if args.command == "bench":
        return cmd_bench(args)
    if args.command == "web":
        return cmd_web(args)
    if args.command in ("fast", "full", "ci"):
        return cmd_aggregate(args, mode=args.command)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
