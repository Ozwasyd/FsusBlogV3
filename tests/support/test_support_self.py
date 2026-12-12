"""Unit tests for shared tests/support infrastructure (no PG or network required)."""
from __future__ import annotations

import argparse
import pathlib
import re
import struct
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from tools.build import compiler_signature
from tests.support.aeds_client import (
    aeds_text,
    crc16_aeds,
    decode_aeds,
    decode_mfa_challenge_result_proof,
    encode_aeds,
    make_tiny_png,
)
from tests.support.binaries import find_stale_binaries
from tests.support.http_client import cookie_header, parse_cookie_jar
from tests.support.junit_runner import _matches_any, write_junit_xml
from tests.support.pg_cluster import _validate_ident, free_tcp_port
from tests.support.webauthn import SoftPasskey, p256_sign_der, p256_verify_raw_hex


def _der_to_raw_hex(der: bytes) -> str:
    assert der[0] == 0x30
    idx = 2
    assert der[idx] == 0x02
    r_len = der[idx + 1]
    r_val = int.from_bytes(der[idx + 2 : idx + 2 + r_len], "big")
    idx += 2 + r_len
    assert der[idx] == 0x02
    s_len = der[idx + 1]
    s_val = int.from_bytes(der[idx + 2 : idx + 2 + s_len], "big")
    return f"{r_val:064x}{s_val:064x}"


class SupportInfrastructureTest(unittest.TestCase):
    def test_free_tcp_port_returns_valid_ephemeral_port(self) -> None:
        port = free_tcp_port()
        self.assertGreater(port, 0)
        self.assertLessEqual(port, 65535)

    def test_validate_ident_accepts_safe_identifiers_and_rejects_injection(self) -> None:
        self.assertEqual(_validate_ident("fsusblog_v3", "database"), "fsusblog_v3")
        self.assertEqual(_validate_ident("fsus_app_2", "role"), "fsus_app_2")
        for bad in ("", "1abc", "a; DROP TABLE x;", "UpperCase", "has-dash"):
            with self.assertRaises(ValueError):
                _validate_ident(bad, "database")

    @patch("tools.test._run", return_value=0)
    @patch("tools.test.ensure_binaries")
    def test_benchmark_suites_share_clean_build(self, ensure, run) -> None:
        from tools.test import BENCHMARK_SUITES, cmd_bench
        args = argparse.Namespace(suite=",".join(BENCHMARK_SUITES), no_build=False, clean=True, jobs=2, tcp=False)
        self.assertEqual(cmd_bench(args), 0)
        ensure.assert_called_once()
        self.assertTrue(ensure.call_args.kwargs["clean"])
        self.assertFalse(ensure.call_args.kwargs["no_lto"])
        self.assertEqual(set(ensure.call_args.kwargs["targets"]), {"prod", "bench"})
        self.assertEqual(set(ensure.call_args.args[0]), {
            "fsusblog-bench-native", "fsusblog-bench-pg", "fsusblog-cli",
            "fsusblog-server", "fsusblog-plugin-worker",
        })
        self.assertEqual(run.call_count, len(BENCHMARK_SUITES))
        for suite in ("transport", "http1", "h2-upload", "http3", "h3-udp", "h3-udp-upload", "crc16", "aeds", "sha2", "aead", "worker-queue", "handoff", "handoff-idle", "tls-fairness", "quic", "quic-reorder"):
            self.assertEqual(sum(f"--{suite}" in call.args[0] for call in run.call_args_list), 1)

    @patch("tools.build.subprocess.run")
    def test_native_build_signature_tracks_resolved_cpu(self, run) -> None:
        flags = ["-O3", "-march=native"]
        run.return_value.stderr = b'clang -target-cpu x86-64 -target-feature +aes'
        first = compiler_signature("clang++", flags, "std.cppm", "lib")
        self.assertEqual(first, compiler_signature("clang++", flags, "std.cppm", "lib"))
        self.assertIn("-march=native", run.call_args.args[0])
        self.assertIn("-###", run.call_args.args[0])
        run.return_value.stderr = b'clang -target-cpu x86-64 -target-feature -aes'
        self.assertNotEqual(first, compiler_signature("clang++", flags, "std.cppm", "lib"))

    def test_find_stale_binaries_reports_missing_binary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stale = find_stale_binaries(["nonexistent-binary-for-test"], source_roots=[pathlib.Path(tmp)])
            self.assertEqual(stale, ["nonexistent-binary-for-test"])

    def test_aeds_frame_roundtrip_and_crc(self) -> None:
        payload = aeds_text("hello fsus") + struct.pack("<I", 42)
        frame = encode_aeds(32771, payload)
        ft, decoded = decode_aeds(frame)
        self.assertEqual(ft, 32771)
        self.assertEqual(decoded, payload)
        self.assertEqual(crc16_aeds(b"123456789"), 0x4B37)
        with self.assertRaises(AssertionError):
            decode_aeds(b"BAD!" + frame[4:])

    def test_decode_mfa_challenge_result_proof(self) -> None:
        pay = bytearray(296)
        pay[4] = 1
        proof = b"proof-token-1234567890"
        pay[168 : 168 + len(proof)] = proof
        self.assertEqual(decode_mfa_challenge_result_proof(encode_aeds(51, bytes(pay))), "proof-token-1234567890")

    def test_make_tiny_png_has_valid_signature(self) -> None:
        png = make_tiny_png()
        self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
        self.assertIn(b"IHDR", png)
        self.assertIn(b"IEND", png)

    def test_cookie_jar_parsing_and_header_formatting(self) -> None:
        jar: dict[str, str] = {}
        parse_cookie_jar(jar, ["a=1; Path=/; HttpOnly", "b=two; Secure"])
        self.assertEqual(jar, {"a": "1", "b": "two"})
        self.assertEqual(cookie_header(jar), "a=1; b=two")
        parse_cookie_jar(jar, ["a=; Max-Age=0"])
        self.assertEqual(jar, {"b": "two"})

    def test_soft_passkey_p256_sign_and_verify(self) -> None:
        key = SoftPasskey("127.0.0.1", "http://127.0.0.1:8080")
        msg = b"fsus-transparency-checkpoint-payload"
        der_sig = p256_sign_der(key.priv, msg)
        raw_hex = _der_to_raw_hex(der_sig)
        self.assertTrue(p256_verify_raw_hex((key.pub_x, key.pub_y), msg, raw_hex))
        self.assertFalse(p256_verify_raw_hex((key.pub_x, key.pub_y), msg + b"x", raw_hex))

        state_tok = "s" * 43
        reg_frame = key.make_registration(state_tok, b"\x11" * 32, b"\x22" * 16)
        self.assertEqual(decode_aeds(reg_frame)[0], 66)
        assert_frame = key.make_assertion(state_tok, b"\x33" * 32, discoverable=True)
        self.assertEqual(decode_aeds(assert_frame)[0], 67)

    def test_junit_writer_and_filter_matcher(self) -> None:
        self.assertTrue(_matches_any("tests.e2e.test_01_security_auth.SecurityAuthE2ETest.test_01_x", ["test_01"]))
        self.assertTrue(_matches_any("tests.e2e.test_06_v1_moderation_zk.ModTest.test_zk", ["*moderation*"]))
        self.assertFalse(_matches_any("tests.e2e.test_06_v1_moderation_zk.ModTest.test_zk", ["test_09"]))
        with tempfile.TemporaryDirectory() as tmp:
            xml_path = pathlib.Path(tmp) / "out.xml"
            write_junit_xml(
                xml_path,
                "e2e",
                [
                    ("tests.e2e.Mod.test_ok", "pass", 0.123, "", ""),
                    ("tests.e2e.Mod.test_skip", "skipped", 0.001, "tier=full", ""),
                ],
            )
            root = ET.parse(xml_path).getroot()
            self.assertEqual(root.attrib["tests"], "2")
            self.assertEqual(root.attrib["skipped"], "1")

    def test_v3_frontend_routes_exist_in_backend(self) -> None:
        repo = pathlib.Path(__file__).resolve().parents[2]
        backend_paths: set[str] = set()
        for src_dir in (repo / "src" / "server_domains", repo / "src" / "http_public"):
            for cpp in src_dir.rglob("*.cpp"):
                txt = cpp.read_text(encoding="utf-8", errors="ignore")
                for m in re.finditer(r'"(/api/[^"]+)"', txt):
                    backend_paths.add(re.sub(r"\{[^}]+\}", "{}", m.group(1)))

        mismatches: list[str] = []
        for contract in sorted((repo / "web" / "contracts").glob("v3-*.ts")):
            txt = contract.read_text(encoding="utf-8")
            for m in re.finditer(r"(?:'(/api/[^']+)'|`(/api/[^`]+)`)", txt):
                raw = m.group(1) or m.group(2)
                if "${enable ? 'enable' : 'disable'}" in raw:
                    expanded = [
                        raw.replace("${enable ? 'enable' : 'disable'}", "enable"),
                        raw.replace("${enable ? 'enable' : 'disable'}", "disable"),
                    ]
                else:
                    expanded = [raw]
                for item in expanded:
                    no_q = item.split("?", 1)[0]
                    if no_q.endswith("${query}"):
                        no_q = no_q[: -len("${query}")]
                    v = re.sub(r"\$\{[^}]+\}", "{}", no_q)
                    if v not in backend_paths:
                        mismatches.append(f"{contract.name}: {raw} -> {v}")
        self.assertEqual(mismatches, [], f"V3 frontend contract routes missing from C++ backend: {mismatches}")


if __name__ == "__main__":
    unittest.main()
