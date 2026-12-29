#!/usr/bin/env python3
"""
convert_eph.py -- Convert RINEX navigation files to u-blox MGA assistance messages.

Reads RINEX 2/3/4 GPS, QZSS, GLONASS, Galileo, and BeiDou navigation files and produces UBX
binary files containing MGA ephemeris (EPH), health, ionosphere, UTC, and time offset
messages for assisted GNSS startup.

Dependencies: None (Python 3.10+ standard library only)

Usage:
  convert_eph.py brdc0380.26n -o eph.ubx
  convert_eph.py brdc0380.26n -o eph.ubx --time 2026-02-07T16:00
  convert_eph.py brdc0380.26n -o eph.ubx --systems GPS,QZSS,GAL
"""

import argparse
import contextlib
import datetime
import gzip
import math
import re
import struct
import sys


@contextlib.contextmanager
def _open_text(filepath):
    """Yield a text stream for a plain or gzip-compressed RINEX file."""
    if filepath.endswith('.gz'):
        with gzip.open(filepath, 'rt', encoding='ascii', errors='replace') as f:
            yield f
    else:
        with open(filepath, 'r', encoding='ascii', errors='replace') as f:
            yield f


# ---- RINEX 2 manual parser ----

# Field order for RINEX 2 GPS/QZSS navigation records (after header line)
# 7 data lines x 4 values = 28 parameters
RINEX2_NAV_FIELDS = [
    # Line 2
    'IODE', 'Crs', 'DeltaN', 'M0',
    # Line 3
    'Cuc', 'Eccentricity', 'Cus', 'sqrtA',
    # Line 4
    'Toe', 'Cic', 'Omega0', 'Cis',
    # Line 5
    'Io', 'Crc', 'omega', 'OmegaDot',
    # Line 6
    'IDOT', 'CodesL2', 'GPSWeek', 'L2Pflag',
    # Line 7
    'SVacc', 'health', 'TGD', 'IODC',
    # Line 8
    'TransTime', 'FitIntvl',
]

# Field order for RINEX GLONASS navigation records (after header line)
# 3 data lines x 4 values = 12 parameters
RINEX_GLO_FIELDS = [
    # Line 2
    'X', 'dX', 'dX2', 'health',
    # Line 3
    'Y', 'dY', 'dY2', 'FreqNum',
    # Line 4
    'Z', 'dZ', 'dZ2', 'AgeOpInfo',
]


_GLO_SCALE_FIELDS = frozenset({'X', 'Y', 'Z', 'dX', 'dY', 'dZ', 'dX2', 'dY2', 'dZ2'})


def _parse_rinex2_float(s):
    """Parse RINEX FORTRAN-style float (D/d exponent -> E)."""
    s = s.strip()
    if not s:
        return float('nan')
    return float(s.replace('D', 'E').replace('d', 'e'))


def _parse_fixed_fields(lines, field_names, indent, *, glo_scale=False):
    """Parse 4-column x 19-char fixed-width RINEX ephemeris data lines."""
    fields = {}
    field_idx = 0
    num_fields = len(field_names)
    for raw_line in lines:
        line = raw_line.rstrip('\r\n')
        for col in range(4):
            if field_idx >= num_fields:
                return fields
            start = indent + col * 19
            val = _parse_rinex2_float(line[start:start+19])
            fname = field_names[field_idx]
            if glo_scale and fname in _GLO_SCALE_FIELDS:
                val *= 1000.0
            fields[fname] = val
            field_idx += 1
    return fields


def _record_to_nav(by_sv, sv_label, epoch, fields):
    """Store one parsed record into per-SV epoch map with Galileo I/NAV preference."""
    sv_epochs = by_sv.setdefault(sv_label, {})
    existing = sv_epochs.get(epoch)
    if existing is None:
        sv_epochs[epoch] = fields
    elif sv_label[0] == 'E':
        if _is_inav(fields.get('DataSrc', float('nan'))) and not _is_inav(
                existing.get('DataSrc', float('nan'))):
            sv_epochs[epoch] = fields


def _finalize_nav(by_sv):
    """Filter F/NAV-only epochs for Galileo SVs with I/NAV data and sort ascending."""
    nav = {}
    for sv_label, epochs_map in by_sv.items():
        if sv_label[0] == 'E':
            has_inav = any(
                _is_inav(f.get('DataSrc', float('nan')))
                for f in epochs_map.values()
            )
            if has_inav:
                epochs_map = {
                    ep: f for ep, f in epochs_map.items()
                    if math.isnan(f.get('DataSrc', float('nan')))
                    or _is_inav(f.get('DataSrc', float('nan')))
                }
        if epochs_map:
            nav[sv_label] = sorted(epochs_map.items())
    return nav or None


def _is_end_of_header(line):
    """True if line is a standard RINEX END OF HEADER record."""
    return line[60:].strip() == 'END OF HEADER'


class _BestEpochSelector:
    """Track winning RINEX block per SV so float parsing runs only on winners."""

    def __init__(self, target_time=None, max_age_hours=4.0, *, is_rinex2=False):
        self.target_time = target_time
        self.max_age_hours = max_age_hours
        self.is_rinex2 = is_rinex2
        self._candidates = {}   # SV -> {epoch: [(block, dsrc), ...]} in file order
        self._inav_blocks = {}  # Galileo SV -> I/NAV blocks, ignoring time window and sentinel
        self._has_inav = {}     # Galileo SV -> bool, once resolved

    def mark_inav(self, sv_label, block):
        """Record an I/NAV block; it counts only if it later parses."""
        self._inav_blocks.setdefault(sv_label, []).append(block)

    def consider(self, sv_label, epoch, block, dsrc=None):
        """Evaluate one valid-sentinel record as a candidate winner for sv_label."""
        if self.target_time is not None:
            age_limit = min(self.max_age_hours, 1.0) if sv_label[0] == 'R' else self.max_age_hours
            if abs((epoch - self.target_time).total_seconds()) / 3600.0 > age_limit:
                return

        self._candidates.setdefault(sv_label, {}).setdefault(epoch, []).append((block, dsrc))

    def _parse_block(self, sv_label, block):
        if self.is_rinex2:
            return _parse_rinex2_nav_record(block)
        prefix = sv_label[0]
        if prefix == 'R':
            return _parse_rinex3_glo_record(block)
        if prefix == 'C':
            return _parse_rinex3_nav_record(block, 'C', RINEX3_BDS_FIELDS)
        fields = RINEX3_GAL_FIELDS if prefix == 'E' else RINEX3_NAV_FIELDS
        return _parse_rinex3_nav_record(block, 'GJRE', fields)

    def _sv_has_inav(self, sv_label):
        """Match _finalize_nav: only a successfully parsed I/NAV record counts."""
        if sv_label not in self._has_inav:
            self._has_inav[sv_label] = any(
                self._parse_block(sv_label, block) for block in self._inav_blocks.get(sv_label, ())
            )
        return self._has_inav[sv_label]

    def _epoch_winner(self, sv_label, records):
        """Match _record_to_nav: first parsed record wins, Galileo I/NAV over others."""
        if sv_label[0] == 'E':
            records = sorted(
                records, key=lambda rec: not (rec[1] is not None and _is_inav(rec[1])),
            )
        for block, dsrc in records:
            res = self._parse_block(sv_label, block)
            if res:
                return res, dsrc
        return None, None

    def materialize(self):
        """Parse full fields for winning blocks (with fallback on malformed epochs)."""
        nav = {}
        for sv_label, by_epoch in self._candidates.items():
            if self.target_time is None:
                ordered = sorted(by_epoch.items(), key=lambda item: item[0], reverse=True)
            else:
                ordered = sorted(
                    by_epoch.items(),
                    key=lambda item: (abs((item[0] - self.target_time).total_seconds()), item[0]),
                )
            for _, records in ordered:
                res, dsrc = self._epoch_winner(sv_label, records)
                if res is None:
                    continue
                if (sv_label[0] == 'E' and dsrc is not None and math.isfinite(dsrc)
                        and not _is_inav(dsrc) and self._sv_has_inav(sv_label)):
                    continue
                nav[res[0]] = [(res[1], res[2])]
                break
        return nav or None


def _is_valid_sentinel(sentinel, val):
    """True when a sentinel value marks a usable record.

    Merged files carry all-zero placeholder records, so sqrtA must also be positive.
    """
    return math.isfinite(val) and (sentinel != 'sqrtA' or val > 0)


def _has_valid_sentinel(block, line_idx, col_start, sentinel):
    """True when the sentinel float field on block[line_idx] marks a usable record."""
    if len(block) <= line_idx:
        return False
    try:
        val = _parse_rinex2_float(block[line_idx].rstrip('\r\n')[col_start:col_start+19])
    except (ValueError, OverflowError):
        return False
    return _is_valid_sentinel(sentinel, val)


def _extract_rinex2_meta(lines):
    """Extract (sv_label, epoch_dt, offset) from a RINEX 2 record header."""
    header = lines[0].rstrip('\r\n')
    if len(header) < 22:
        return None
    sv_char = header[0]
    if sv_char.isalpha():
        prefix = sv_char
        offset = 1
        sv_slice = header[1:3]
    else:
        prefix = 'G'
        offset = 0
        sv_slice = header[0:2]
    if not sv_slice.strip().isdigit():
        return None
    base = 2 + offset
    try:
        yy = int(header[base:base+3])
        year = yy + 2000 if yy < 80 else yy + 1900
        epoch = (datetime.datetime(
            year,
            int(header[base+3:base+6]),
            int(header[base+6:base+9]),
            int(header[base+9:base+12]),
            int(header[base+12:base+15]),
        ) + datetime.timedelta(seconds=float(header[base+15:base+20])))
    except (ValueError, IndexError, OverflowError):
        return None
    return f'{prefix}{int(sv_slice):02d}', epoch, offset


def _parse_rinex2_nav_record(lines):
    """Parse one RINEX 2 navigation record (8 lines).

    Handles both GPS (numeric SV) and QZSS (J-prefix) RINEX 2 formats.
    QZSS records have a 1-character offset due to 'J' system identifier.

    Returns: (sv_label, epoch_dt, field_dict) or None on error.
    """
    meta = _extract_rinex2_meta(lines)
    if meta is None:
        return None
    sv_label, epoch, offset = meta
    header = lines[0].rstrip('\r\n')

    # Parse clock parameters (3 x D19.12) and 7 data lines
    clk_base = 22 + offset
    try:
        fields = {
            'SVclockBias': _parse_rinex2_float(header[clk_base:clk_base+19]),
            'SVclockDrift': _parse_rinex2_float(header[clk_base+19:clk_base+38]),
            'SVclockDriftRate': _parse_rinex2_float(header[clk_base+38:clk_base+57]),
        }
        fields.update(_parse_fixed_fields(lines[1:8], RINEX2_NAV_FIELDS, 3 + offset))
    except (ValueError, IndexError, OverflowError) as e:
        print(f"  Warning: skipping malformed record {sv_label} @ {epoch}: {e}",
              file=sys.stderr)
        return None
    return sv_label, epoch, fields


def parse_rinex2_nav(filepath, systems=None, *, best_only=False,
                     target_time=None, max_age_hours=4.0):
    """Parse RINEX 2 navigation file into per-SV epoch records.

    Returns dict mapping SV label to sorted list of (epoch_dt, fields), or None.
    """
    # Only GPS and QZSS records use the RINEX 2 field layout parsed here.
    prefixes = [p for p in _systems_to_prefixes(systems) if p in 'GJ']
    selector = _BestEpochSelector(target_time, max_age_hours, is_rinex2=True) if best_only else None
    by_sv = {}
    with _open_text(filepath) as f:
        for line in f:
            if _is_end_of_header(line):
                break
        data_lines = f.readlines()

    i = 0
    while i + 7 < len(data_lines):
        line = data_lines[i]
        if not line.strip():
            i += 1
            continue
        block = data_lines[i:i+8]
        meta = _extract_rinex2_meta(block)
        if meta is None:
            i += 1
            continue
        sv_label, epoch, offset = meta
        if sv_label[0] not in prefixes:
            i += 8
            continue
        if selector is not None:
            if _has_valid_sentinel(block, 2, 60 + offset, 'sqrtA'):
                selector.consider(sv_label, epoch, block)
        else:
            result = _parse_rinex2_nav_record(block)
            if result:
                _record_to_nav(by_sv, *result)
        i += 8

    return selector.materialize() if selector is not None else _finalize_nav(by_sv)


# ---- RINEX 3 / 4 manual parser ----

RINEX3_NAV_FIELDS = RINEX2_NAV_FIELDS

RINEX3_GAL_FIELDS = [
    'IODnav', 'Crs', 'DeltaN', 'M0',
    'Cuc', 'Eccentricity', 'Cus', 'sqrtA',
    'Toe', 'Cic', 'Omega0', 'Cis',
    'Io', 'Crc', 'omega', 'OmegaDot',
    'IDOT', 'DataSrc', 'GALWeek', 'spare0',
    'SISA', 'health', 'BGDe5a', 'BGDe5b',
    'TransTime', 'spare1',
]

RINEX3_BDS_FIELDS = [
    'AODE', 'Crs', 'DeltaN', 'M0',
    'Cuc', 'Eccentricity', 'Cus', 'sqrtA',
    'Toe', 'Cic', 'Omega0', 'Cis',
    'Io', 'Crc', 'omega', 'OmegaDot',
    'IDOT', 'spare0', 'BDTWeek', 'spare1',
    'SVacc', 'SatH1', 'TGD1', 'TGD2',
    'TransTime', 'AODC', 'spare2', 'spare3',
]


def _extract_rinex3_meta(header_line, allowed_systems=None):
    """Extract (sv_label, epoch_dt) from a RINEX 3/4 record header line."""
    header = header_line.rstrip('\r\n')
    if len(header) < 23:
        return None
    prefix = header[0]
    if allowed_systems is not None and prefix not in allowed_systems:
        return None
    sv_slice = header[1:3]
    if not sv_slice.strip().isdigit():
        return None
    try:
        epoch = (datetime.datetime(
            int(header[4:8]), int(header[9:11]), int(header[12:14]),
            int(header[15:17]), int(header[18:20]),
        ) + datetime.timedelta(seconds=int(header[21:23])))
    except (ValueError, IndexError, OverflowError):
        return None
    return f'{prefix}{int(sv_slice):02d}', epoch


def _parse_rinex3_nav_record(lines, allowed_systems='GJ', field_names=None):
    """Parse one RINEX 3/4 GPS/QZSS/Galileo/BeiDou navigation record (8 lines).

    Returns: (sv_label, epoch_dt, field_dict) or None on error/skip.
    """
    if field_names is None:
        field_names = RINEX3_NAV_FIELDS
    meta = _extract_rinex3_meta(lines[0], allowed_systems=allowed_systems)
    if meta is None:
        return None
    sv_label, epoch = meta
    header = lines[0].rstrip('\r\n')

    try:
        fields = {
            'SVclockBias': _parse_rinex2_float(header[23:42]),
            'SVclockDrift': _parse_rinex2_float(header[42:61]),
            'SVclockDriftRate': _parse_rinex2_float(header[61:80]),
        }
        fields.update(_parse_fixed_fields(lines[1:8], field_names, 4))
    except (ValueError, IndexError, OverflowError) as e:
        print(f"  Warning: skipping malformed record {sv_label} @ {epoch}: {e}",
              file=sys.stderr)
        return None
    return sv_label, epoch, fields


def _parse_rinex3_glo_record(lines):
    """Parse one RINEX 3/4 GLONASS navigation record (4 lines).

    Note: multiplies GLONASS X..dZ2 by 1000 (km->m) to match
    build_mga_glo_eph() expectations.

    Returns: (sv_label, epoch_dt, field_dict) or None on error.
    """
    meta = _extract_rinex3_meta(lines[0], allowed_systems='R')
    if meta is None:
        return None
    sv_label, epoch = meta
    header = lines[0].rstrip('\r\n')

    try:
        fields = {
            'SVclockBias': _parse_rinex2_float(header[23:42]),
            'SVrelFreqBias': _parse_rinex2_float(header[42:61]),
            'MessageFrameTime': _parse_rinex2_float(header[61:80]),
        }
        fields.update(_parse_fixed_fields(lines[1:4], RINEX_GLO_FIELDS, 4, glo_scale=True))
    except (ValueError, IndexError, OverflowError) as e:
        print(f"  Warning: skipping malformed record {sv_label} @ {epoch}: {e}",
              file=sys.stderr)
        return None
    return sv_label, epoch, fields


def _detect_rinex_version(filepath):
    """Detect RINEX version and type from first header line.

    Returns (major_version, file_type) e.g. (3, 'MIXED') or (2, 'GPS').
    """
    with _open_text(filepath) as f:
        line = f.readline()
    version_str = line[0:9].strip()
    try:
        version = float(version_str)
    except ValueError:
        return 0, 'UNKNOWN'
    if not math.isfinite(version) or version < 2:
        return 0, 'UNKNOWN'
    major = int(version)

    # File type indicator
    type_field = line[40:60].strip().upper()
    if 'MIXED' in type_field or 'M' == type_field:
        file_type = 'MIXED'
    elif 'J' in line[40:41]:
        file_type = 'QZSS'
    else:
        file_type = 'GPS'

    return major, file_type


_RECORD_LINES = {'G': 8, 'J': 8, 'R': 4, 'E': 8, 'C': 8, 'I': 8, 'S': 4}
_RINEX4_EPH_TYPES = {
    'G': ('', 'LNAV'),
    'J': ('', 'LNAV'),
    'R': ('', 'FDMA'),
    'E': ('', 'INAV', 'FNAV'),
    'C': ('D1', 'D2'),
}


def _iter_rinex3_blocks(f):
    """Yield (sys_char, block_lines) for RINEX 3 navigation records."""
    for line in f:
        if len(line) < 23:
            continue
        sys_char = line[0]
        if sys_char not in _RECORD_LINES or not line[1:3].strip().isdigit():
            continue
        n_lines = _RECORD_LINES[sys_char]
        yield sys_char, line, n_lines


def _handle_rinex3_block(sys_char, block, prefixes, by_sv, selector):
    """Route a framed RINEX 3/4 record block to full parsing or best-epoch selection."""
    if selector is not None:
        meta = _extract_rinex3_meta(block[0], allowed_systems=prefixes)
        if meta is None:
            return
        sv_label, epoch = meta
        if sys_char == 'R':
            if _has_valid_sentinel(block, 1, 4, 'X'):
                selector.consider(sv_label, epoch, block)
            return
        dsrc = None
        if sys_char == 'E' and len(block) > 5:
            try:
                dsrc = _parse_rinex2_float(block[5].rstrip('\r\n')[23:42])
            except (ValueError, OverflowError) as e:
                print(f"  Warning: skipping malformed record {sv_label} @ {epoch}: {e}",
                      file=sys.stderr)
                return
        if sys_char == 'E' and dsrc is not None and _is_inav(dsrc):
            selector.mark_inav(sv_label, block)
        if _has_valid_sentinel(block, 2, 61, 'sqrtA'):
            selector.consider(sv_label, epoch, block, dsrc=dsrc)
        return

    if sys_char == 'R':
        res = _parse_rinex3_glo_record(block)
    elif sys_char == 'E':
        res = _parse_rinex3_nav_record(block, prefixes, RINEX3_GAL_FIELDS)
    elif sys_char == 'C':
        res = _parse_rinex3_nav_record(block, prefixes, RINEX3_BDS_FIELDS)
    else:
        res = _parse_rinex3_nav_record(block, prefixes)
    if res:
        _record_to_nav(by_sv, *res)


def _parse_rinex4_blocks(f, prefixes, by_sv, selector):
    """Stream RINEX 4 body records framed on '> ' markers."""
    current_meta = None
    body = []

    def _flush():
        if current_meta is None:
            return
        rtype, sys_char, msg_type = current_meta
        if rtype != 'EPH' or sys_char not in prefixes:
            return
        if msg_type not in _RINEX4_EPH_TYPES.get(sys_char, ()):
            return
        rec = [ln for ln in body if ln.strip()]
        need = _RECORD_LINES[sys_char]
        if len(rec) >= need:
            _handle_rinex3_block(sys_char, rec[:need], prefixes, by_sv, selector)

    for line in f:
        if line.startswith('>'):
            _flush()
            body = []
            tok = line[1:].split()
            rtype = tok[0] if tok else ''
            sv_tok = tok[1] if len(tok) > 1 else ''
            msg_type = tok[2] if len(tok) > 2 else ''
            current_meta = (rtype, sv_tok[:1], msg_type)
        elif current_meta is not None:
            body.append(line)
    _flush()


def parse_rinex3_nav(filepath, systems='GJREC', *, best_only=False,
                     target_time=None, max_age_hours=4.0):
    """Parse RINEX 3 or 4 navigation file, extracting only specified systems.

    Supports GPS (G), QZSS (J), GLONASS (R), Galileo (E), and BeiDou (C) D1/D2.

    Returns dict mapping SV label to sorted list of (epoch_dt, fields), or None.
    """
    prefixes = _systems_to_prefixes(systems)
    selector = _BestEpochSelector(target_time, max_age_hours) if best_only else None
    by_sv = {}

    with _open_text(filepath) as f:
        first_line = f.readline()
        try:
            ver = float(first_line[0:9].strip())
            major_ver = int(ver) if math.isfinite(ver) else 3
        except (ValueError, OverflowError):
            major_ver = 3
        if not _is_end_of_header(first_line):
            for line in f:
                if _is_end_of_header(line):
                    break

        if major_ver >= 4:
            _parse_rinex4_blocks(f, prefixes, by_sv, selector)
        else:
            for sys_char, header_line, n_lines in _iter_rinex3_blocks(f):
                if sys_char not in prefixes:
                    for _ in range(n_lines - 1):
                        next(f, None)
                    continue
                block = [header_line]
                for _ in range(n_lines - 1):
                    nxt = next(f, None)
                    if nxt is None:
                        break
                    block.append(nxt)
                if len(block) < n_lines:
                    break
                _handle_rinex3_block(sys_char, block, prefixes, by_sv, selector)

    return selector.materialize() if selector is not None else _finalize_nav(by_sv)


GAL_INAV_MASK = 0x05  # DataSrc bit 0: I/NAV E1-B, bit 2: I/NAV E5b-I (bit 1: F/NAV E5a-I)


def _is_inav(datasrc):
    """True for a Galileo DataSrc value of an I/NAV record (E1-B or E5b-I)."""
    return math.isfinite(datasrc) and (int(datasrc) & GAL_INAV_MASK) != 0


# Per-constellation valid u-blox MGA svId ranges (GLONASS slot is a 5-bit field: 1-31).
# BeiDou PRNs go up to 63 and QZSS up to J10, but u-blox specifies MGA-BDS-EPH for
# svId 1-37 and MGA-QZSS-EPH for svId 1-5 only.
_SV_RANGES = {'G': (1, 32), 'J': (1, 5), 'R': (1, 31), 'E': (1, 36), 'C': (1, 37)}
_SV_SYSTEMS = {'G': 'GPS', 'J': 'QZSS', 'R': 'GLO', 'E': 'GAL', 'C': 'BDS'}
_SYSTEM_TO_PREFIX = {v: k for k, v in _SV_SYSTEMS.items()}
_SV_LABEL_RE = re.compile(r'([GJREC])([0-9]{2})')


def _systems_to_prefixes(systems):
    """Convert None, system-name set (e.g. {'GPS', 'GAL'}), or prefix string to prefix chars."""
    if systems is None:
        return 'GJREC'
    if isinstance(systems, str):
        return systems
    return ''.join(_SYSTEM_TO_PREFIX.get(s, s if s in _SV_SYSTEMS else '') for s in systems)


def parse_sv_label(sv_label, *, systems=None):
    """Parse a plain SV label (e.g. 'R03') into (prefix, sv_num), or None if invalid.

    Rejects suffixed labels (such as '_N') and out-of-range svIds.
    """
    m = _SV_LABEL_RE.fullmatch(str(sv_label))
    if m is None:
        return None
    prefix, sv_num = m.group(1), int(m.group(2))
    if systems is not None and _SV_SYSTEMS[prefix] not in systems:
        return None
    lo, hi = _SV_RANGES[prefix]
    if not lo <= sv_num <= hi:
        return None
    return prefix, sv_num


def _supported_svs(nav, systems):
    """Return sorted (sv_label, prefix, sv_id) for SVs that MGA messages can address.

    Out-of-range SVs are reported in one warning per system.
    """
    supported = []
    skipped = {}
    for sv_label in sorted(nav):
        parsed = parse_sv_label(sv_label, systems=systems)
        if parsed is not None:
            supported.append((sv_label, *parsed))
        elif _SV_LABEL_RE.fullmatch(sv_label) and _SV_SYSTEMS[sv_label[0]] in systems:
            skipped.setdefault(sv_label[0], []).append(sv_label)
    for prefix, labels in skipped.items():
        lo, hi = _SV_RANGES[prefix]
        print(f"Warning: skipping {', '.join(labels)} (svId outside {lo}-{hi})", file=sys.stderr)
    return supported


def load_rinex_nav(filepath, systems=None, *, best_only=False,
                   target_time=None, max_age_hours=4.0):
    """Load RINEX 2/3/4 navigation file into per-SV epoch records.

    Returns dict mapping SV label ('G##', 'J##', 'R##', 'E##', 'C##') to sorted
    list of (epoch_dt, fields_dict) tuples (or {} when valid RINEX matches nothing).
    """
    prefixes = _systems_to_prefixes(systems)
    major_ver, _ = _detect_rinex_version(filepath)
    if major_ver < 2:
        raise RuntimeError(f"Could not parse {filepath} (unsupported RINEX format)")

    if major_ver >= 3:
        nav = parse_rinex3_nav(
            filepath, systems=prefixes, best_only=best_only,
            target_time=target_time, max_age_hours=max_age_hours,
        )
    else:
        nav = parse_rinex2_nav(
            filepath, systems=prefixes, best_only=best_only,
            target_time=target_time, max_age_hours=max_age_hours,
        )

    return nav or {}


# ---- GPS time utilities ----

# GPS epoch: January 6, 1980 00:00:00 UTC
GPS_EPOCH = datetime.datetime(1980, 1, 6, 0, 0, 0)
SECONDS_PER_WEEK = 604800
BDT_GPST_OFFSET_SECONDS = 14
BDT_EPOCH = datetime.datetime(2006, 1, 1)
BDT_GPST_OFFSET_WEEKS = (BDT_EPOCH - GPS_EPOCH).days // 7


def datetime_to_gps_seconds(dt):
    """Convert datetime.datetime to total GPS seconds since epoch."""
    return (dt - GPS_EPOCH).total_seconds()


def datetime_to_gps_week_toc(dt):
    """Convert datetime.datetime to (gps_week, toc_seconds_of_week)."""
    total_secs = datetime_to_gps_seconds(dt)
    week = int(total_secs // SECONDS_PER_WEEK)
    toc = total_secs - week * SECONDS_PER_WEEK
    return week, toc


def _parse_iso_datetime(s):
    """Parse an ISO-8601 date or datetime string into a naive UTC datetime."""
    s = s.strip()
    if s.endswith(('Z', 'z')):
        s = s[:-1] + '+00:00'
    try:
        dt = datetime.datetime.fromisoformat(s)
    except ValueError:
        d = datetime.date.fromisoformat(s)
        return datetime.datetime(d.year, d.month, d.day)
    if dt.tzinfo is not None:
        dt = dt.astimezone(datetime.timezone.utc).replace(tzinfo=None)
    return dt


# ---- UBX message construction ----

def ubx_checksum(data):
    """Compute UBX Fletcher-8 checksum over class+id+length+payload."""
    ck_a, ck_b = 0, 0
    for b in data:
        ck_a = (ck_a + b) & 0xFF
        ck_b = (ck_b + ck_a) & 0xFF
    return bytes([ck_a, ck_b])


def create_ubx_message(msg_class, msg_id, payload):
    """Build a complete UBX message with sync, header, payload, and checksum."""
    header = struct.pack('<BBBBH', 0xB5, 0x62, msg_class, msg_id, len(payload))
    ck = ubx_checksum(header[2:] + payload)
    return header + payload + ck


# ---- URA lookup table (IS-GPS-200) ----

URA_TABLE = [2.4, 3.4, 4.85, 6.85, 9.65, 13.65, 24, 48,
             96, 192, 384, 768, 1536, 3072, 6144, 6145]


def ura_meters_to_index(ura_m):
    """Convert URA accuracy in meters to URA index (0-15)."""
    if math.isnan(ura_m):
        return 0
    for i, threshold in enumerate(URA_TABLE):
        if ura_m <= threshold:
            return i
    return 15


def sisa_meters_to_index(sisa_m):
    """Convert Galileo SISA accuracy in meters to SISA index (0-255).

    Per Galileo OS-SIS-ICD Table 76:
      Index 0-49:   0-49 cm in 1 cm steps
      Index 50-74:  50-98 cm in 2 cm steps
      Index 75-99:  100-196 cm in 4 cm steps
      Index 100-125: 200-600 cm in 16 cm steps
      Index 255:    NAPA (No Accuracy Prediction Available)
    """
    if math.isnan(sisa_m):
        return 255  # NAPA
    sisa_cm = sisa_m * 100.0
    if sisa_cm < 0:
        idx = 0
    elif sisa_cm <= 49:
        idx = max(0, min(49, round(sisa_cm)))
    elif sisa_cm <= 98:
        idx = max(50, min(74, 50 + round((sisa_cm - 50) / 2)))
    elif sisa_cm <= 196:
        idx = max(75, min(99, 75 + round((sisa_cm - 100) / 4)))
    elif sisa_cm <= 600:
        idx = max(100, min(125, 100 + round((sisa_cm - 200) / 16)))
    else:
        idx = 255  # NAPA
    return idx


# ---- Scaling: RINEX SI -> UBX raw integers ----

def scale_signed(value, lsb, bits):
    """Scale a RINEX float to a signed integer with given LSB and bit width.

    Args:
        value: RINEX value in SI units
        lsb: least significant bit scaling factor
        bits: target bit width (for clamping)
    Returns:
        signed integer clamped to [-2^(bits-1), 2^(bits-1)-1]
    """
    raw = round(value / lsb)
    min_val = -(1 << (bits - 1))
    max_val = (1 << (bits - 1)) - 1
    return max(min_val, min(max_val, raw))


def scale_unsigned(value, lsb, bits):
    """Scale a RINEX float to an unsigned integer with given LSB and bit width."""
    raw = round(value / lsb)
    max_val = (1 << bits) - 1
    return max(0, min(max_val, raw))


def scale_angular_signed(value_rad, lsb, bits):
    """Scale a RINEX angular value (radians) to semi-circles, then to raw integer.

    RINEX stores angles in radians. UBX uses semi-circles (value/pi).
    """
    semicircles = value_rad / math.pi
    return scale_signed(semicircles, lsb, bits)


def scale_angular_unsigned(value_rad, lsb, bits):
    """Scale a RINEX angular value (radians) to unsigned semi-circle raw integer."""
    semicircles = value_rad / math.pi
    return scale_unsigned(semicircles, lsb, bits)


# ---- Build MGA-GPS-EPH / MGA-QZSS-EPH payload ----

def rinex_epoch_to_mga_eph(sv_id, epoch_data, toc_seconds):
    """Convert one RINEX ephemeris epoch to MGA-GPS/QZSS-EPH raw integers.

    Args:
        sv_id: satellite PRN number (1-32 for GPS, 1-5 for QZSS)
        epoch_data: dict-like with RINEX field values (floats)
        toc_seconds: Toc in seconds of GPS week

    Returns:
        dict of raw integer values ready for build_mga_eph_payload()
    """
    # Integer fields (no scaling needed beyond rounding)
    iodc = int(epoch_data['IODC'])
    sv_health = int(epoch_data['health'])
    ura_index = ura_meters_to_index(epoch_data['SVacc'])

    # FitInterval: 0 = 4h, 1 = >4h
    fit_intvl = epoch_data.get('FitIntvl', 4.0)
    fit_interval = 0 if (math.isnan(fit_intvl) or fit_intvl <= 4.0) else 1

    # Time fields: seconds -> /16
    toc_raw = scale_unsigned(toc_seconds, 16, 16)
    toe_raw = scale_unsigned(epoch_data['Toe'], 16, 16)

    # Clock parameters
    tgd_raw = scale_signed(epoch_data['TGD'], 2**-31, 8)
    af2_raw = scale_signed(epoch_data['SVclockDriftRate'], 2**-55, 8)
    af1_raw = scale_signed(epoch_data['SVclockDrift'], 2**-43, 16)
    af0_raw = scale_signed(epoch_data['SVclockBias'], 2**-31, 32)

    # Orbital: non-angular
    crs_raw = scale_signed(epoch_data['Crs'], 2**-5, 16)
    crc_raw = scale_signed(epoch_data['Crc'], 2**-5, 16)
    cuc_raw = scale_signed(epoch_data['Cuc'], 2**-29, 16)
    cus_raw = scale_signed(epoch_data['Cus'], 2**-29, 16)
    cic_raw = scale_signed(epoch_data['Cic'], 2**-29, 16)
    cis_raw = scale_signed(epoch_data['Cis'], 2**-29, 16)
    e_raw = scale_unsigned(epoch_data['Eccentricity'], 2**-33, 32)
    sqrtA_raw = scale_unsigned(epoch_data['sqrtA'], 2**-19, 32)

    # Orbital: angular (radians -> semi-circles -> raw)
    deltaN_raw = scale_angular_signed(epoch_data['DeltaN'], 2**-43, 16)
    m0_raw = scale_angular_signed(epoch_data['M0'], 2**-31, 32)
    omega0_raw = scale_angular_signed(epoch_data['Omega0'], 2**-31, 32)
    i0_raw = scale_angular_signed(epoch_data['Io'], 2**-31, 32)
    omega_raw = scale_angular_signed(epoch_data['omega'], 2**-31, 32)
    omegaDot_raw = scale_angular_signed(epoch_data['OmegaDot'], 2**-43, 32)
    idot_raw = scale_angular_signed(epoch_data['IDOT'], 2**-43, 16)

    return {
        'sv_id': sv_id,
        'fit_interval': fit_interval,
        'ura_index': ura_index,
        'sv_health': sv_health,
        'tgd': tgd_raw,
        'iodc': iodc,
        'toc': toc_raw,
        'af2': af2_raw,
        'af1': af1_raw,
        'af0': af0_raw,
        'crs': crs_raw,
        'deltaN': deltaN_raw,
        'm0': m0_raw,
        'cuc': cuc_raw,
        'cus': cus_raw,
        'e': e_raw,
        'sqrtA': sqrtA_raw,
        'toe': toe_raw,
        'cic': cic_raw,
        'omega0': omega0_raw,
        'cis': cis_raw,
        'crc': crc_raw,
        'i0': i0_raw,
        'omega': omega_raw,
        'omegaDot': omegaDot_raw,
        'idot': idot_raw,
    }


def build_mga_eph_payload(raw):
    """Build 68-byte MGA-GPS/QZSS-EPH payload from raw integer dict.

    Field order verified against pyubx2 v1.2.59 (not u-blox PDF).
    """
    payload = struct.pack('<BBBBBBBb',
        0x01,                   # type
        0x00,                   # version
        raw['sv_id'],           # svId
        0x00,                   # reserved0
        raw['fit_interval'],    # fitInterval
        raw['ura_index'],       # uraIndex
        raw['sv_health'],       # svHealth
        raw['tgd'],             # tgd (I1)
    )
    payload += struct.pack('<HH',
        raw['iodc'],            # iodc (U2)
        raw['toc'],             # toc (U2)
    )
    payload += struct.pack('<Bbh',
        0x00,                   # reserved1 (U1)
        raw['af2'],             # af2 (I1)
        raw['af1'],             # af1 (I2)
    )
    payload += struct.pack('<i',
        raw['af0'],             # af0 (I4)
    )
    payload += struct.pack('<hh',
        raw['crs'],             # crs (I2)
        raw['deltaN'],          # deltaN (I2)
    )
    payload += struct.pack('<i',
        raw['m0'],              # m0 (I4)
    )
    payload += struct.pack('<hh',
        raw['cuc'],             # cuc (I2)
        raw['cus'],             # cus (I2)
    )
    payload += struct.pack('<II',
        raw['e'] & 0xFFFFFFFF,  # e (U4)
        raw['sqrtA'] & 0xFFFFFFFF,  # sqrtA (U4)
    )
    payload += struct.pack('<Hh',
        raw['toe'],             # toe (U2)
        raw['cic'],             # cic (I2)
    )
    payload += struct.pack('<i',
        raw['omega0'],          # omega0 (I4)
    )
    payload += struct.pack('<hh',
        raw['cis'],             # cis (I2)
        raw['crc'],             # crc (I2)
    )
    payload += struct.pack('<i',
        raw['i0'],              # i0 (I4)
    )
    payload += struct.pack('<i',
        raw['omega'],           # omega (I4)
    )
    payload += struct.pack('<i',
        raw['omegaDot'],        # omegaDot (I4)
    )
    payload += struct.pack('<hH',
        raw['idot'],            # idot (I2)
        0x0000,                 # reserved2 (U2)
    )

    assert len(payload) == 68, f"Payload must be 68 bytes, got {len(payload)}"
    return payload


def convert_epoch(sv_id, epoch_data, toc_seconds, msg_id):
    """Full conversion: RINEX epoch -> complete UBX message bytes.

    Args:
        sv_id: PRN number
        epoch_data: RINEX field values
        toc_seconds: Toc in seconds of GPS week
        msg_id: 0x00 for GPS, 0x05 for QZSS
    Returns:
        bytes: complete UBX message
    """
    raw = rinex_epoch_to_mga_eph(sv_id, epoch_data, toc_seconds)
    payload = build_mga_eph_payload(raw)
    return create_ubx_message(0x13, msg_id, payload)


# ---- Build MGA-GAL-EPH payload ----

def rinex_epoch_to_mga_gal_eph(sv_id, epoch_data, toc_seconds):
    """Convert one RINEX Galileo ephemeris epoch to MGA-GAL-EPH raw integers.

    Args:
        sv_id: Galileo PRN number (1-36)
        epoch_data: dict-like with RINEX Galileo field values (floats)
        toc_seconds: Toc in seconds of GPS week

    Returns:
        dict of raw integer values ready for build_mga_gal_eph_payload()
    """
    # IODnav: direct integer (10-bit, U2)
    iod_nav = int(epoch_data['IODnav'])

    # Health decomposition from RINEX 'health' bitmask
    health = int(epoch_data['health'])
    health_e1b = (health >> 1) & 0x03
    data_validity_e1b = health & 0x01
    health_e5b = (health >> 7) & 0x03
    data_validity_e5b = (health >> 6) & 0x01

    # SISA index
    sisa_index = sisa_meters_to_index(epoch_data['SISA'])

    # Time fields: LSB = 60s for Galileo (not 16s like GPS)
    toc_raw = scale_unsigned(toc_seconds, 60, 16)
    toe_raw = scale_unsigned(epoch_data['Toe'], 60, 16)

    # Clock parameters (different scales from GPS)
    af0_raw = scale_signed(epoch_data['SVclockBias'], 2**-34, 32)    # I4
    af1_raw = scale_signed(epoch_data['SVclockDrift'], 2**-46, 32)   # I4 (not I2!)
    af2_raw = scale_signed(epoch_data['SVclockDriftRate'], 2**-59, 8)  # I1

    # BGD E1/E5b group delay
    bgd_e1e5b_raw = scale_signed(epoch_data['BGDe5b'], 2**-32, 16)  # I2

    # Orbital: non-angular (same scaling as GPS)
    crs_raw = scale_signed(epoch_data['Crs'], 2**-5, 16)
    crc_raw = scale_signed(epoch_data['Crc'], 2**-5, 16)
    cuc_raw = scale_signed(epoch_data['Cuc'], 2**-29, 16)
    cus_raw = scale_signed(epoch_data['Cus'], 2**-29, 16)
    cic_raw = scale_signed(epoch_data['Cic'], 2**-29, 16)
    cis_raw = scale_signed(epoch_data['Cis'], 2**-29, 16)
    e_raw = scale_unsigned(epoch_data['Eccentricity'], 2**-33, 32)
    sqrtA_raw = scale_unsigned(epoch_data['sqrtA'], 2**-19, 32)

    # Orbital: angular (same scaling as GPS)
    deltaN_raw = scale_angular_signed(epoch_data['DeltaN'], 2**-43, 16)
    m0_raw = scale_angular_signed(epoch_data['M0'], 2**-31, 32)
    omega0_raw = scale_angular_signed(epoch_data['Omega0'], 2**-31, 32)
    i0_raw = scale_angular_signed(epoch_data['Io'], 2**-31, 32)
    omega_raw = scale_angular_signed(epoch_data['omega'], 2**-31, 32)
    omegaDot_raw = scale_angular_signed(epoch_data['OmegaDot'], 2**-43, 32)
    idot_raw = scale_angular_signed(epoch_data['IDOT'], 2**-43, 16)

    return {
        'sv_id': sv_id,
        'iodNav': iod_nav,
        'deltaN': deltaN_raw,
        'm0': m0_raw,
        'e': e_raw,
        'sqrtA': sqrtA_raw,
        'omega0': omega0_raw,
        'i0': i0_raw,
        'omega': omega_raw,
        'omegaDot': omegaDot_raw,
        'idot': idot_raw,
        'cuc': cuc_raw,
        'cus': cus_raw,
        'crc': crc_raw,
        'crs': crs_raw,
        'cic': cic_raw,
        'cis': cis_raw,
        'toe': toe_raw,
        'af0': af0_raw,
        'af1': af1_raw,
        'af2': af2_raw,
        'sisaIndex': sisa_index,
        'toc': toc_raw,
        'bgdE1E5b': bgd_e1e5b_raw,
        'healthE1B': health_e1b,
        'dataValidityE1B': data_validity_e1b,
        'healthE5b': health_e5b,
        'dataValidityE5b': data_validity_e5b,
    }


def build_mga_gal_eph_payload(raw):
    """Build 76-byte MGA-GAL-EPH payload from raw integer dict.

    Field order verified against pyubx2 MGA-GAL-EPH definition.
    """
    payload = struct.pack('<BBBBHhiIIiiiihhhhhhhHiibBHhHBBBBI',
        0x01,                       # type (U1)
        0x00,                       # version (U1)
        raw['sv_id'],               # svId (U1)
        0x00,                       # reserved0 (U1)
        raw['iodNav'] & 0xFFFF,     # iodNav (U2)
        raw['deltaN'],              # deltaN (I2)
        raw['m0'],                  # m0 (I4)
        raw['e'] & 0xFFFFFFFF,      # e (U4)
        raw['sqrtA'] & 0xFFFFFFFF,  # sqrtA (U4)
        raw['omega0'],              # omega0 (I4)
        raw['i0'],                  # i0 (I4)
        raw['omega'],               # omega (I4)
        raw['omegaDot'],            # omegaDot (I4)
        raw['idot'],                # iDot (I2)
        raw['cuc'],                 # cuc (I2)
        raw['cus'],                 # cus (I2)
        raw['crc'],                 # crc (I2)
        raw['crs'],                 # crs (I2)
        raw['cic'],                 # cic (I2)
        raw['cis'],                 # cis (I2)
        raw['toe'],                 # toe (U2)
        raw['af0'],                 # af0 (I4)
        raw['af1'],                 # af1 (I4)
        raw['af2'],                 # af2 (I1)
        raw['sisaIndex'] & 0xFF,    # sisaIndexE1E5b (U1)
        raw['toc'],                 # toc (U2)
        raw['bgdE1E5b'],            # bgdE1E5b (I2)
        0x0000,                     # reserved1 (U2)
        raw['healthE1B'] & 0xFF,    # healthE1B (U1)
        raw['dataValidityE1B'] & 0xFF,  # dataValidityE1B (U1)
        raw['healthE5b'] & 0xFF,    # healthE5b (U1)
        raw['dataValidityE5b'] & 0xFF,  # dataValidityE5b (U1)
        0,                          # reserved2 (U4)
    )

    assert len(payload) == 76, f"Payload must be 76 bytes, got {len(payload)}"
    return payload


def convert_gal_epoch(sv_id, epoch_data, toc_seconds):
    """Full conversion: RINEX Galileo epoch -> complete UBX message bytes.

    Args:
        sv_id: Galileo PRN number (1-36)
        epoch_data: RINEX Galileo field values
        toc_seconds: Toc in seconds of GPS week
    Returns:
        bytes: complete UBX message (class=0x13, id=0x02)
    """
    raw = rinex_epoch_to_mga_gal_eph(sv_id, epoch_data, toc_seconds)
    payload = build_mga_gal_eph_payload(raw)
    return create_ubx_message(0x13, 0x02, payload)


# ---- Build MGA-BDS-EPH payload ----

def rinex_epoch_to_mga_bds_eph(sv_id, epoch_data, toc_seconds):
    """Convert one RINEX BeiDou ephemeris epoch to MGA-BDS-EPH raw integers.

    RINEX supplies the clock epoch in BDT. Pass its Sunday-based seconds
    of week directly, without converting the timestamp to GPS time.
    """
    sat_h1 = int(epoch_data['SatH1'])
    iodc = int(epoch_data['AODC']) & 0xFF
    iode = int(epoch_data['AODE']) & 0xFF
    urai_index = ura_meters_to_index(epoch_data['SVacc'])

    # Time fields: LSB = 8s (wider/finer than GPS's 16s)
    toc_raw = scale_unsigned(toc_seconds, 8, 32)
    toe_raw = scale_unsigned(epoch_data['Toe'], 8, 32)

    # Clock parameters (BDS-specific scales, wider than GPS)
    a0_raw = scale_signed(epoch_data['SVclockBias'], 2**-33, 32)
    a1_raw = scale_signed(epoch_data['SVclockDrift'], 2**-50, 32)
    a2_raw = scale_signed(epoch_data['SVclockDriftRate'], 2**-66, 16)

    # Only TGD1 is carried in MGA-BDS-EPH, in units of 0.1 ns.
    tgd1_raw = scale_signed(epoch_data['TGD1'], 1e-10, 16)

    # Orbital: non-angular. Cuc/Cus/Cic/Cis/Crc/Crs use BDS-specific
    # scale/width, distinct from GPS.
    crs_raw = scale_signed(epoch_data['Crs'], 2**-6, 32)
    crc_raw = scale_signed(epoch_data['Crc'], 2**-6, 32)
    cuc_raw = scale_signed(epoch_data['Cuc'], 2**-31, 32)
    cus_raw = scale_signed(epoch_data['Cus'], 2**-31, 32)
    cic_raw = scale_signed(epoch_data['Cic'], 2**-31, 32)
    cis_raw = scale_signed(epoch_data['Cis'], 2**-31, 32)
    e_raw = scale_unsigned(epoch_data['Eccentricity'], 2**-33, 32)
    sqrtA_raw = scale_unsigned(epoch_data['sqrtA'], 2**-19, 32)

    # Orbital: angular -- same semi-circle scale factors as GPS/Galileo
    # (these match GPS's IS-GPS-200-style constants and widths exactly).
    deltaN_raw = scale_angular_signed(epoch_data['DeltaN'], 2**-43, 16)
    m0_raw = scale_angular_signed(epoch_data['M0'], 2**-31, 32)
    omega0_raw = scale_angular_signed(epoch_data['Omega0'], 2**-31, 32)
    i0_raw = scale_angular_signed(epoch_data['Io'], 2**-31, 32)
    omega_raw = scale_angular_signed(epoch_data['omega'], 2**-31, 32)
    omegaDot_raw = scale_angular_signed(epoch_data['OmegaDot'], 2**-43, 32)
    idot_raw = scale_angular_signed(epoch_data['IDOT'], 2**-43, 16)

    return {
        'sv_id': sv_id,
        'sat_h1': sat_h1,
        'iodc': iodc,
        'iode': iode,
        'urai_index': urai_index,
        'a2': a2_raw,
        'a1': a1_raw,
        'a0': a0_raw,
        'toc': toc_raw,
        'tgd1': tgd1_raw,
        'toe': toe_raw,
        'sqrtA': sqrtA_raw,
        'e': e_raw,
        'omega': omega_raw,
        'deltaN': deltaN_raw,
        'idot': idot_raw,
        'm0': m0_raw,
        'omega0': omega0_raw,
        'omegaDot': omegaDot_raw,
        'i0': i0_raw,
        'cuc': cuc_raw,
        'cus': cus_raw,
        'crc': crc_raw,
        'crs': crs_raw,
        'cic': cic_raw,
        'cis': cis_raw,
    }


def build_mga_bds_eph_payload(raw):
    """Build the 88-byte MGA-BDS-EPH payload from raw integers."""
    payload = struct.pack('<BBBBBBhiiIhBBIIIihhiiiiiiiiiiI',
        0x01,                       # type (U1)
        0x00,                       # version (U1)
        raw['sv_id'],                # svId (U1)
        0x00,                       # reserved0 (U1)
        raw['sat_h1'] & 0xFF,        # SatH1 (U1)
        raw['iodc'],                 # IODC (U1)
        raw['a2'],                   # a2 (I2)
        raw['a1'],                   # a1 (I4)
        raw['a0'],                   # a0 (I4)
        raw['toc'],                  # toc (U4)
        raw['tgd1'],                 # TGD1 (I2)
        raw['urai_index'] & 0xFF,    # URAI (U1)
        raw['iode'],                  # IODE (U1)
        raw['toe'],                  # toe (U4)
        raw['sqrtA'],                # sqrtA (U4)
        raw['e'],                    # e (U4)
        raw['omega'],                # omega (I4)
        raw['deltaN'],               # Deltan (I2)
        raw['idot'],                 # IDOT (I2)
        raw['m0'],                   # M0 (I4)
        raw['omega0'],               # Omega0 (I4)
        raw['omegaDot'],             # OmegaDot (I4)
        raw['i0'],                   # i0 (I4)
        raw['cuc'],                  # Cuc (I4)
        raw['cus'],                  # Cus (I4)
        raw['crc'],                  # Crc (I4)
        raw['crs'],                  # Crs (I4)
        raw['cic'],                  # Cic (I4)
        raw['cis'],                  # Cis (I4)
        0,                          # reserved1 (U4)
    )

    assert len(payload) == 88, f"Payload must be 88 bytes, got {len(payload)}"
    return payload


def convert_bds_epoch(sv_id, epoch_data, toc_seconds):
    """Full conversion: RINEX BeiDou epoch -> complete UBX message bytes.

    Args:
        sv_id: BeiDou PRN number (1-37)
        epoch_data: RINEX BeiDou field values
        toc_seconds: Toc in seconds of week
    Returns:
        bytes: complete UBX message (class=0x13, id=0x03)
    """
    raw = rinex_epoch_to_mga_bds_eph(sv_id, epoch_data, toc_seconds)
    payload = build_mga_bds_eph_payload(raw)
    return create_ubx_message(0x13, 0x03, payload)


# ---- Build MGA-*-HEALTH messages ----

def build_mga_gps_health(health_map):
    """Build MGA-GPS-HEALTH message (class=0x13, id=0x00, 40-byte payload).

    Args:
        health_map: dict {sv_id(1-32): health_byte(U1)} from RINEX SVhealth field.
                    6 LSBs used. 0 = healthy. Missing SVs default to 0.
    Returns:
        bytes: complete UBX message
    """
    payload = struct.pack('<BB2s',
        0x04,               # type
        0x00,               # version
        b'\x00\x00',        # reserved1
    )
    # healthCode[32]: one byte per GPS SV 1-32
    for sv in range(1, 33):
        payload += struct.pack('<B', health_map.get(sv, 0) & 0x3F)
    payload += b'\x00\x00\x00\x00'  # reserved2
    assert len(payload) == 40
    return create_ubx_message(0x13, 0x00, payload)


def build_mga_qzss_health(health_map):
    """Build MGA-QZSS-HEALTH message (class=0x13, id=0x05, 12-byte payload).

    Args:
        health_map: dict {sv_id(1-5): health_byte(U1)} from RINEX SVhealth field.
                    6 LSBs used. 0 = healthy. Missing SVs default to 0.
    Returns:
        bytes: complete UBX message
    """
    payload = struct.pack('<BB2s',
        0x04,               # type
        0x00,               # version
        b'\x00\x00',        # reserved1
    )
    # healthCode[5]: one byte per QZSS SV 1-5
    for sv in range(1, 6):
        payload += struct.pack('<B', health_map.get(sv, 0) & 0x3F)
    payload += b'\x00\x00\x00'  # reserved2
    assert len(payload) == 12
    return create_ubx_message(0x13, 0x05, payload)


# ---- Build MGA-GPS-IONO / MGA-GPS-UTC from RINEX header ----

def _hdr_float(s):
    s = s.strip().replace('D', 'E').replace('d', 'e')
    return float(s) if s else 0.0


def parse_rinex_header(path):
    """Extract ionospheric, UTC, and leap second parameters from RINEX nav header.

    Handles RINEX 3/4 labels (IONOSPHERIC CORR, TIME SYSTEM CORR, LEAP SECONDS)
    and RINEX 2 labels (ION ALPHA, ION BETA, DELTA-UTC: A0,A1,T,W, LEAP SECONDS).
    Blank coefficient fields (e.g. the 4th field of the RINEX 3 GAL line) are
    read as 0.0, and a malformed line is skipped instead of aborting the whole
    header.

    Returns dict with keys like 'GPSA', 'GPSB', 'GPUT', 'QZSA', 'QZSB', 'QZUT', 'LEAP'.
    """
    params = {}
    with _open_text(path) as f:
        for line in f:
            label = line[60:].strip()
            if label == 'END OF HEADER':
                break
            try:
                if label == 'IONOSPHERIC CORR':
                    key = line[:4].strip()
                    params[key] = [_hdr_float(line[5 + i*12 : 5 + (i+1)*12]) for i in range(4)]
                elif label == 'TIME SYSTEM CORR':
                    key = line[:4].strip()
                    params[key] = {'a0': _hdr_float(line[5:22]), 'a1': _hdr_float(line[22:38]),
                                   'tot': int(line[38:45].strip()), 'wnt': int(line[45:50].strip())}
                elif label == 'ION ALPHA':
                    params['GPSA'] = [_hdr_float(line[2 + i*12 : 2 + (i+1)*12]) for i in range(4)]
                elif label == 'ION BETA':
                    params['GPSB'] = [_hdr_float(line[2 + i*12 : 2 + (i+1)*12]) for i in range(4)]
                elif label == 'DELTA-UTC: A0,A1,T,W':
                    params['GPUT'] = {'a0': _hdr_float(line[3:22]), 'a1': _hdr_float(line[22:41]),
                                      'tot': int(line[41:50].strip()), 'wnt': int(line[50:59].strip())}
                elif label == 'LEAP SECONDS':
                    fut = [line[6 + k*6 : 12 + k*6].strip() for k in range(3)]
                    sysid = line[24:27].strip()
                    # Normalize BeiDou-only RINEX 3 headers to the GPS convention.
                    is_bdt = sysid in ('BDT', 'BDS')
                    offset = BDT_GPST_OFFSET_SECONDS if is_bdt else 0
                    params['LEAP'] = int(line[:6]) + offset
                    if all(fut) and (is_bdt or sysid in ('', 'GPS')):
                        dtlsf, wnlsf, dn = map(int, fut)
                        if is_bdt:
                            if not 0 <= dn <= 6:
                                continue
                            wnlsf += BDT_GPST_OFFSET_WEEKS
                            dn += 1
                        params['LEAP_FUTURE'] = {'dtlsf': dtlsf + offset, 'wnlsf': wnlsf,
                                                 'dn': dn}
            except ValueError as e:
                print(f"  Warning: skipping header line {label!r}: {e}", file=sys.stderr)
    return params


def _rec_float(s):
    """Float from a RINEX 4 record field; a blank field is a truncated record, not 0."""
    s = s.strip().replace('D', 'E').replace('d', 'e')
    if not s:
        raise ValueError('blank field')
    return float(s)


def _gps_week_tow(t):
    total = (t - datetime.datetime(1980, 1, 6)).total_seconds()
    return int(total // 604800), int(round(total % 604800))


def parse_rinex4_records(path):
    """Extract STO and ION records from the body of a RINEX 4 nav file.

    RINEX 4 moves system time offsets and ionospheric parameters out of the
    header into "> STO" and "> ION" records. For each time offset type (GPUT,
    GAUT, GAGP, GLUT, GLGP, QZUT, ...) and each ionospheric model (GPS and
    QZSS Klobuchar, Galileo NeQuick) the record with the latest epoch is kept.
    A record with a blank or malformed field is skipped with a warning (a blank
    field means a truncated record, not a zero coefficient). Returns the same
    keys as parse_rinex_header(); RINEX 2/3 files give {}.
    """
    params = {}
    newest = {}
    with _open_text(path) as f:
        try:
            if float(f.readline()[:9]) < 4:
                return params
        except ValueError:
            return params
        lines = f.read().splitlines()
    i = 0
    while i < len(lines) and lines[i][60:].strip() != 'END OF HEADER':
        i += 1
    i += 1
    while i < len(lines):
        line = lines[i]
        if not line.startswith('> '):
            i += 1
            continue
        tok = line[2:].split()
        rtype = tok[0] if tok else ''
        sv = tok[1] if len(tok) > 1 else ''
        body = []
        j = i + 1
        while j < len(lines) and not lines[j].startswith('>'):
            body.append(lines[j])
            j += 1
        try:
            if rtype in ('STO', 'ION') and body:
                ep = body[0].split()
                y, mo, d, h, mi = (int(x) for x in ep[:5])
                sec = float(ep[5])
                epoch = datetime.datetime(y, mo, d, h, mi) + datetime.timedelta(seconds=sec)
                if rtype == 'STO' and len(body) >= 2:
                    code = ep[6]
                    a0 = _rec_float(body[1][23:42])
                    a1 = _rec_float(body[1][42:61])
                    wnt, tot = _gps_week_tow(epoch)
                    if code == 'BDUT':
                        wnt -= BDT_GPST_OFFSET_WEEKS
                    if code not in newest or epoch > newest[code]:
                        newest[code] = epoch
                        params[code] = {'a0': a0, 'a1': a1, 'tot': tot, 'wnt': wnt}
                elif rtype == 'ION':
                    vals = [_rec_float(body[0][23 + k*19 : 42 + k*19]) for k in range(3)]
                    for extra in body[1:]:
                        for k in range(4):
                            field = extra[4 + k*19 : 23 + k*19]
                            if field.strip():
                                vals.append(_rec_float(field))
                    sysid = sv[:1]
                    if sysid in ('G', 'J') and len(vals) >= 8:
                        a, b = ('GPSA', 'GPSB') if sysid == 'G' else ('QZSA', 'QZSB')
                        if a not in newest or epoch > newest[a]:
                            newest[a] = epoch
                            params[a] = vals[0:4]
                            params[b] = vals[4:8]
                    elif sysid == 'E' and len(vals) >= 3:
                        if 'GAL' not in newest or epoch > newest['GAL']:
                            newest['GAL'] = epoch
                            params['GAL'] = (vals + [0.0])[0:4]
        except (ValueError, IndexError) as e:
            print(f"  Warning: skipping RINEX 4 {rtype} record for {sv}: {e}", file=sys.stderr)
        i = j
    return params


def build_mga_gps_iono(gpsa, gpsb):
    """Build MGA-GPS-IONO message (class=0x13, id=0x00, 16-byte payload).

    Args:
        gpsa: list of 4 Klobuchar alpha parameters (floats, SI units)
        gpsb: list of 4 Klobuchar beta parameters (floats, SI units)
    Returns:
        bytes: complete UBX message
    """
    # Scaling from u-blox spec (same as GPS ICD):
    # alpha: 2^-30, 2^-27, 2^-24, 2^-24
    # beta:  2^11, 2^14, 2^16, 2^16
    a_scales = [2**-30, 2**-27, 2**-24, 2**-24]
    b_scales = [2**11, 2**14, 2**16, 2**16]

    a_raw = [max(-128, min(127, round(gpsa[i] / a_scales[i]))) for i in range(4)]
    b_raw = [max(-128, min(127, round(gpsb[i] / b_scales[i]))) for i in range(4)]

    payload = struct.pack('<BB2s4b4b4s',
        0x06,               # type
        0x00,               # version
        b'\x00\x00',        # reserved1
        *a_raw,             # alpha0-3 (I1)
        *b_raw,             # beta0-3 (I1)
        b'\x00\x00\x00\x00',  # reserved2
    )
    assert len(payload) == 16
    return create_ubx_message(0x13, 0x00, payload)


def build_mga_gps_utc(gput, leap_seconds, leap_future=None):
    """Build MGA-GPS-UTC message (class=0x13, id=0x00, 20-byte payload).

    Args:
        gput: dict with 'a0', 'a1', 'tot' (seconds), 'wnt' (full GPS week)
        leap_seconds: current UTC-GPS leap seconds (int)
        leap_future: optional dict with 'dtlsf', 'wnlsf' (GPS week), 'dn' from
            the RINEX 3/4 LEAP SECONDS header line. Without it no leap second
            change is announced (dtLSF = dtLS, WNlsf = DN = 0).
    Returns:
        bytes: complete UBX message
    """
    # utcA0: I4, scaled 2^-30 s
    # utcA1: I4, scaled 2^-50 s/s
    # utcDtLS: I1, current leap seconds
    # utcTot: U1, scaled 2^12 s (tot / 4096)
    # utcWNt: U1, 8-bit truncated GPS week
    # utcWNlsf, utcDN, utcDtLSF: leap second event (RINEX 3/4 LEAP SECONDS)
    a0_raw = round(gput['a0'] / 2**-30)
    a0_raw = max(-2**31, min(2**31 - 1, a0_raw))
    a1_raw = round(gput['a1'] / 2**-50)
    a1_raw = max(-2**31, min(2**31 - 1, a1_raw))
    tot_raw = round(gput['tot'] / 4096) & 0xFF
    wnt_raw = gput['wnt'] & 0xFF

    if leap_future:
        wnlsf_raw = leap_future['wnlsf'] & 0xFF
        dn_raw = leap_future['dn'] & 0xFF
        dtlsf = leap_future['dtlsf']
    else:
        wnlsf_raw, dn_raw, dtlsf = 0, 0, leap_seconds
    payload = struct.pack('<BB2siibBBBBb2s',
        0x05,               # type
        0x00,               # version
        b'\x00\x00',        # reserved1
        a0_raw,             # utcA0 (I4)
        a1_raw,             # utcA1 (I4)
        leap_seconds,       # utcDtLS (I1)
        tot_raw,            # utcTot (U1)
        wnt_raw,            # utcWNt (U1)
        wnlsf_raw,          # utcWNlsf (U1)
        dn_raw,             # utcDN (U1)
        dtlsf,              # utcDtLSF (I1)
        b'\x00\x00',        # reserved2
    )
    assert len(payload) == 20, f"Expected 20, got {len(payload)}"
    return create_ubx_message(0x13, 0x00, payload)


def build_mga_bds_utc(bdut, leap_seconds, leap_future=None):
    """Encode a BDUT reference week and GPS-based RINEX leap data as MGA-BDS-UTC."""
    dtls = leap_seconds - BDT_GPST_OFFSET_SECONDS
    wnlsf, dn, dtlsf = 0, 0, dtls
    if leap_future and 1 <= leap_future['dn'] <= 7:
        # RINEX 3.05 table A5: BDT counts weeks from 2006 and days from zero.
        wnlsf = (leap_future['wnlsf'] - BDT_GPST_OFFSET_WEEKS) & 0xFF
        dn = leap_future['dn'] - 1
        dtlsf = leap_future['dtlsf'] - BDT_GPST_OFFSET_SECONDS

    # BDUT already uses BDT weeks. The byte before wnRec is reserved.
    payload = struct.pack('<BB2xiibxBBBb2x', 0x05, 0x00,
                          scale_signed(bdut['a0'], 2**-30, 32),
                          scale_signed(bdut['a1'], 2**-50, 32),
                          dtls, bdut['wnt'] & 0xFF, wnlsf, dn, dtlsf)
    return create_ubx_message(0x13, 0x03, payload)


# ---- Build MGA-GLO-EPH / MGA-GLO-TIMEOFFSET ----

def build_mga_glo_eph(sv_id, epoch_vals, epoch_time):
    """Build MGA-GLO-EPH message (class=0x13, id=0x06, 48-byte payload).

    Args:
        sv_id: GLONASS slot number (1-31)
        epoch_vals: dict of GLONASS ephemeris values (meters/seconds convention)
        epoch_time: datetime.datetime of the epoch (UTC)
    Returns:
        bytes: complete UBX message
    """
    # Position: georinex meters -> km, then scale by 2^11
    x_km = epoch_vals.get('X', 0.0) / 1000.0
    y_km = epoch_vals.get('Y', 0.0) / 1000.0
    z_km = epoch_vals.get('Z', 0.0) / 1000.0
    x_raw = max(-2**31, min(2**31 - 1, round(x_km / 2**-11)))
    y_raw = max(-2**31, min(2**31 - 1, round(y_km / 2**-11)))
    z_raw = max(-2**31, min(2**31 - 1, round(z_km / 2**-11)))

    # Velocity: georinex m/s -> km/s, then scale by 2^20
    dx_kms = epoch_vals.get('dX', 0.0) / 1000.0
    dy_kms = epoch_vals.get('dY', 0.0) / 1000.0
    dz_kms = epoch_vals.get('dZ', 0.0) / 1000.0
    dx_raw = max(-2**31, min(2**31 - 1, round(dx_kms / 2**-20)))
    dy_raw = max(-2**31, min(2**31 - 1, round(dy_kms / 2**-20)))
    dz_raw = max(-2**31, min(2**31 - 1, round(dz_kms / 2**-20)))

    # Acceleration: georinex m/s^2 -> km/s^2, then scale by 2^30
    ddx_kms2 = epoch_vals.get('dX2', 0.0) / 1000.0
    ddy_kms2 = epoch_vals.get('dY2', 0.0) / 1000.0
    ddz_kms2 = epoch_vals.get('dZ2', 0.0) / 1000.0
    ddx_raw = max(-128, min(127, round(ddx_kms2 / 2**-30)))
    ddy_raw = max(-128, min(127, round(ddy_kms2 / 2**-30)))
    ddz_raw = max(-128, min(127, round(ddz_kms2 / 2**-30)))

    # tb: epoch (UTC) -> Moscow time (UTC+3) -> 15-minute interval index
    moscow_min = (epoch_time.hour + 3) * 60 + epoch_time.minute  # Moscow = UTC + 3h
    if moscow_min >= 1440:
        moscow_min -= 1440  # Day wrap
    tb_raw = min(255, max(0, moscow_min // 15))

    # gamma: SVrelFreqBias (dimensionless) -> I2 scaled 2^-40
    gamma = epoch_vals.get('SVrelFreqBias', 0.0)
    gamma_raw = max(-32768, min(32767, round(gamma / 2**-40)))

    # tau: RINEX stores -TauN in SVclockBias; MGA stores TauN
    # So: MGA_tau = -SVclockBias
    sv_clock_bias = epoch_vals.get('SVclockBias', 0.0)
    tau = -sv_clock_bias
    tau_raw = max(-2**31, min(2**31 - 1, round(tau / 2**-30)))

    # E: age of operation info (days)
    e_raw = min(255, max(0, int(epoch_vals.get('AgeOpInfo', 0.0))))

    # B: health (Bn), 3 bits
    bn = min(7, max(0, int(epoch_vals.get('health', 0.0))))

    # H: frequency number (-7 to +13)
    freq_num = int(epoch_vals.get('FreqNum', 0.0))
    freq_num = max(-128, min(127, freq_num))

    # FT: accuracy index -- not available in RINEX, default to 0
    ft = 0

    # M: GLONASS-M flag -- default to 1 (most active sats are GLONASS-M)
    m_type = 1

    # deltaTau: L1-L2 time difference -- not in RINEX, default to 0
    delta_tau_raw = 0

    payload = struct.pack('<BBBBBBBbiiiiiibbbbhBbiI',
        0x01,           # type
        0x00,           # version
        sv_id,          # svId (U1)
        0x00,           # reserved0
        ft,             # FT (U1)
        bn,             # B (U1)
        m_type,         # M (U1)
        freq_num,       # H (I1)
        x_raw,          # x (I4)
        y_raw,          # y (I4)
        z_raw,          # z (I4)
        dx_raw,         # dx (I4)
        dy_raw,         # dy (I4)
        dz_raw,         # dz (I4)
        ddx_raw,        # ddx (I1)
        ddy_raw,        # ddy (I1)
        ddz_raw,        # ddz (I1)
        tb_raw,         # tb (U1)
        gamma_raw,      # gamma (I2)
        e_raw,          # E (U1)
        delta_tau_raw,  # deltaTau (I1)
        tau_raw,        # tau (I4)
        0,              # reserved1 (U4)
    )
    assert len(payload) == 48, f"Expected 48, got {len(payload)}"
    return create_ubx_message(0x13, 0x06, payload)


def _compute_glonass_day_number(dt):
    """Compute GLONASS day number N within 4-year cycle.

    The GLONASS 4-year cycle starts on Jan 1 of each leap year:
    ..., 2020, 2024, 2028, ...

    N = 1 on Jan 1 of the leap year.
    """
    utc_dt = dt.replace(tzinfo=None)
    cycle_start_year = utc_dt.year - (utc_dt.year % 4)
    cycle_start = datetime.datetime(cycle_start_year, 1, 1)
    return (utc_dt - cycle_start).days + 1


def build_mga_glo_timeoffset(glut=None, glgp=None, epoch_time=None):
    """Build MGA-GLO-TIMEOFFSET message (class=0x13, id=0x06, 20-byte payload).

    Args:
        glut: dict with 'a0' (tauC, GLONASS-UTC offset in seconds), or None
        glgp: dict with 'a0' (tauGps, GLONASS-GPS offset in seconds), or None
        epoch_time: datetime.datetime for computing day number N
    Returns:
        bytes: complete UBX message
    """
    # N: day number within 4-year cycle
    if epoch_time is not None:
        n_day = _compute_glonass_day_number(epoch_time)
    else:
        n_day = 0

    # tauC: GLONASS-UTC correction, I4 scaled 2^-27 ns ... actually scaled in seconds
    # pyubx2 scale: 7.450580596923828e-09 = 2^-27 (interpreted as seconds)
    tau_c = glut['a0'] if glut else 0.0
    tau_c_raw = max(-2**31, min(2**31 - 1, round(tau_c / 2**-27)))

    # tauGps: GLONASS-GPS correction, I4 scaled 2^-31 (seconds)
    tau_gps = glgp['a0'] if glgp else 0.0
    tau_gps_raw = max(-2**31, min(2**31 - 1, round(tau_gps / 2**-31)))

    # B1, B2: UT1-UTC correction parameters -- not available from RINEX header
    b1_raw = 0
    b2_raw = 0

    payload = struct.pack('<BBHiihhI',
        0x03,           # type
        0x00,           # version
        n_day & 0xFFFF, # N (U2)
        tau_c_raw,      # tauC (I4)
        tau_gps_raw,    # tauGps (I4)
        b1_raw,         # B1 (I2)
        b2_raw,         # B2 (I2)
        0,              # reserved0 (U4)
    )
    assert len(payload) == 20, f"Expected 20, got {len(payload)}"
    return create_ubx_message(0x13, 0x06, payload)


# ---- Build MGA-GAL-TIMEOFFSET / MGA-GAL-UTC ----

def build_mga_gal_timeoffset(gagp):
    """Build MGA-GAL-TIMEOFFSET message (class=0x13, id=0x02, 12-byte payload).

    Args:
        gagp: dict with 'a0' (Galileo-GPS offset in seconds),
              'a1' (drift), 'tot' (ref time in seconds), 'wnt' (ref week)
    Returns:
        bytes: complete UBX message
    """
    # a0G: I2, scaled 2^-35 seconds
    a0g_raw = scale_signed(gagp['a0'], 2**-35, 16)
    # a1G: I2, scaled 2^-51 seconds/s
    a1g_raw = scale_signed(gagp['a1'], 2**-51, 16)
    # t0G: U1, in units of 3600 seconds
    t0g_raw = round(gagp['tot'] / 3600) & 0xFF
    # wn0G: U1, 8-bit week number
    wn0g_raw = gagp['wnt'] & 0xFF

    payload = struct.pack('<BBHhhBBH',
        0x03,           # type
        0x00,           # version
        0x0000,         # reserved0 (U2)
        a0g_raw,        # a0G (I2)
        a1g_raw,        # a1G (I2)
        t0g_raw,        # t0G (U1)
        wn0g_raw,       # wn0G (U1)
        0x0000,         # reserved1 (U2)
    )
    assert len(payload) == 12, f"Expected 12, got {len(payload)}"
    return create_ubx_message(0x13, 0x02, payload)


def build_mga_gal_utc(gaut, leap_seconds, leap_future=None):
    """Build MGA-GAL-UTC message (class=0x13, id=0x02, 20-byte payload).

    Args:
        gaut: dict with 'a0', 'a1', 'tot' (seconds), 'wnt' (full GPS week)
        leap_seconds: current UTC-GPS leap seconds (int)
    Returns:
        bytes: complete UBX message
    """
    # Same structure as MGA-GPS-UTC but type=0x05 and id=0x02 (GAL).
    # The 8-bit WNlsf is the same for GPS and GST weeks (they differ by 1024).
    if leap_future:
        wnlsf_raw = leap_future['wnlsf'] & 0xFF
        dn_raw = leap_future['dn'] & 0xFF
        dtlsf = leap_future['dtlsf']
    else:
        wnlsf_raw, dn_raw, dtlsf = 0, 0, leap_seconds
    a0_raw = round(gaut['a0'] / 2**-30)
    a0_raw = max(-2**31, min(2**31 - 1, a0_raw))
    a1_raw = round(gaut['a1'] / 2**-50)
    a1_raw = max(-2**31, min(2**31 - 1, a1_raw))
    tot_raw = round(gaut['tot'] / 3600) & 0xFF   # Galileo t0t: 3600 s units (GPS uses 4096)
    wnt_raw = gaut['wnt'] & 0xFF

    payload = struct.pack('<BB2siibBBBBb2s',
        0x05,               # type
        0x00,               # version
        b'\x00\x00',        # reserved1
        a0_raw,             # utcA0 (I4)
        a1_raw,             # utcA1 (I4)
        leap_seconds,       # utcDtLS (I1)
        tot_raw,            # utcTot (U1)
        wnt_raw,            # utcWNt (U1)
        wnlsf_raw,          # utcWNlsf (U1)
        dn_raw,             # utcDN (U1)
        dtlsf,              # utcDtLSF (I1)
        b'\x00\x00',        # reserved2
    )
    assert len(payload) == 20, f"Expected 20, got {len(payload)}"
    return create_ubx_message(0x13, 0x02, payload)


# ---- Epoch selection ----

def select_best_epoch(sv_records, target_time=None, max_age_hours=4.0, sentinel=None):
    """Select the best ephemeris epoch for a satellite.

    Args:
        sv_records: list of (epoch_dt, fields_dict) tuples for one SV
        target_time: datetime.datetime target time (default: latest available)
        max_age_hours: maximum age in hours (default: 4.0, standard ephemeris validity)
        sentinel: field name to check for valid data (default: auto-detect)

    Returns:
        (index, epoch_time) or None if no valid epoch found
    """
    if not sv_records:
        return None

    if sentinel is None:
        if any('sqrtA' in fields for _, fields in sv_records):
            sentinel = 'sqrtA'
        elif any('X' in fields for _, fields in sv_records):
            sentinel = 'X'
        else:
            return None

    valid = [
        (i, ep) for i, (ep, fields) in enumerate(sv_records)
        if sentinel in fields and _is_valid_sentinel(sentinel, fields[sentinel])
    ]
    if not valid:
        return None

    if target_time is None:
        return max(valid, key=lambda item: item[1])

    best_idx, best_ep = min(
        valid,
        key=lambda item: (abs((item[1] - target_time).total_seconds()), item[1]),
    )
    if abs((best_ep - target_time).total_seconds()) / 3600.0 > max_age_hours:
        return None
    return best_idx, best_ep


# ---- Main conversion logic ----

def _encode_eph_message(prefix, sv_id, epoch_vals, epoch_time):
    """Encode one ephemeris record dict into a complete UBX MGA-*-EPH frame."""
    if prefix == 'R':
        return build_mga_glo_eph(sv_id, epoch_vals, epoch_time)
    if prefix == 'E':
        _, toc_seconds = datetime_to_gps_week_toc(epoch_time)
        return convert_gal_epoch(sv_id, epoch_vals, toc_seconds)
    if prefix == 'C':
        _, toc_seconds = datetime_to_gps_week_toc(epoch_time)
        return convert_bds_epoch(sv_id, epoch_vals, toc_seconds)
    msg_id = 0x05 if prefix == 'J' else 0x00
    _, toc_seconds = datetime_to_gps_week_toc(epoch_time)
    return convert_epoch(sv_id, epoch_vals, toc_seconds, msg_id)


def _drop_outdated(selected, max_age_hours):
    """Drop SVs whose newest epoch is too far from the median of their system.

    Merged files can hold leftover records that are years old, and records stamped in
    the future. MGA messages carry no full date, so a receiver cannot tell them apart
    from current ones. The median tolerates both and also works for archived files.

    Args:
        selected: list of (sv_label, prefix, sv_id, record_index, epoch_time)
        max_age_hours: dict mapping system prefix to its age limit in hours
    """
    epochs = {}
    for _, prefix, _, _, epoch_time in selected:
        epochs.setdefault(prefix, []).append(epoch_time)
    # For an even count take the later of the middle two: leftovers are mostly old.
    median = {prefix: sorted(eps)[len(eps) // 2] for prefix, eps in epochs.items()}

    kept, dropped = [], []
    for item in selected:
        sv_label, prefix, _, _, epoch_time = item
        offset = abs((epoch_time - median[prefix]).total_seconds()) / 3600.0
        if offset > max_age_hours[prefix]:
            dropped.append(f"{sv_label} ({epoch_time:%Y-%m-%d %H:%M})")
        else:
            kept.append(item)
    if dropped:
        print(f"Warning: skipping {', '.join(dropped)}: epoch outside max age", file=sys.stderr)
    return kept


def convert_rinex(nav, target_time=None, max_age_hours=4.0, systems=None):
    """Convert parsed RINEX navigation data to list of UBX MGA-EPH messages.

    Args:
        nav: dict mapping SV label to sorted list of (epoch_dt, fields_dict)
        target_time: target time for epoch selection (datetime.datetime)
        max_age_hours: maximum distance from target_time, or without one, from the
            median epoch of the satellite's system (GLONASS capped at 1 hour)
        systems: set of systems to include, e.g. {'GPS', 'QZSS', 'GLO', 'GAL', 'BDS'}
                 (default: all)

    Returns:
        list of (sv_label, ubx_bytes, epoch_time, epoch_vals) tuples
    """
    if systems is None:
        systems = {'GPS', 'QZSS', 'GLO', 'GAL', 'BDS'}

    max_age = dict.fromkeys(_SV_SYSTEMS, max_age_hours)
    # GLONASS ephemeris has shorter validity (~30 min updates)
    max_age['R'] = min(max_age_hours, 1.0)

    selected = []
    for sv_label, prefix, sv_id in _supported_svs(nav, systems):
        sentinel = 'X' if prefix == 'R' else 'sqrtA'
        result = select_best_epoch(nav[sv_label], target_time, max_age[prefix], sentinel=sentinel)
        if result is not None:
            selected.append((sv_label, prefix, sv_id, *result))
    if target_time is None:
        selected = _drop_outdated(selected, max_age)

    messages = []
    for sv_label, prefix, sv_id, idx, epoch_time in selected:
        _, raw_fields = nav[sv_label][idx]
        epoch_vals = {
            var: (0.0 if not math.isfinite(val) else val)
            for var, val in raw_fields.items()
        }

        try:
            ubx_msg = _encode_eph_message(prefix, sv_id, epoch_vals, epoch_time)
            messages.append((sv_label, ubx_msg, epoch_time, epoch_vals))
        except (ValueError, OverflowError, struct.error) as e:
            print(f"  Warning: failed to convert {sv_label}: {e}", file=sys.stderr)

    return messages


# ---- CLI ----

def main():
    parser = argparse.ArgumentParser(
        description='Convert RINEX navigation files to u-blox MGA ephemeris messages',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s brdc0380.26n -o eph.ubx
  %(prog)s brdc0370.26n brdc0370.26q -o eph.ubx
  %(prog)s BRDC00WRD_R_20260390000_01D_MN.rnx -o eph.ubx
  %(prog)s brdc0380.26n -o eph.ubx --time 2026-02-07T16:00
  %(prog)s brdc0380.26n -o eph.ubx --systems GPS
  %(prog)s brdc0380.26n -o eph.ubx --systems GPS,GLO
  %(prog)s brdc0380.26n -o eph.ubx --all-epochs
        """,
    )

    parser.add_argument('input', nargs='+', help='RINEX navigation file(s)')
    parser.add_argument('-o', '--output', required=True, help='Output UBX binary file')
    parser.add_argument('--time', metavar='DATETIME',
        help='Target time for epoch selection (ISO format, e.g. 2026-02-07T16:00). '
             'Default: latest available epoch, subject to --max-age.')
    parser.add_argument('--max-age', type=float, default=4.0, metavar='HOURS',
        help='Maximum distance in hours from --time, or without it from the median epoch of '
             'the same system (default: 4.0, GLONASS capped at 1.0)')
    parser.add_argument('--systems', default='GPS,QZSS,GLO,GAL,BDS',
        help='Comma-separated GNSS systems to include (default: GPS,QZSS,GLO,GAL,BDS)')
    parser.add_argument('--all-epochs', action='store_true',
        help='Output all epochs, not just the best per satellite')
    parser.add_argument('--verbose', '-v', action='store_true',
        help='Show per-satellite conversion details')

    args = parser.parse_args()

    # Parse systems
    systems = set(s.strip().upper() for s in args.systems.split(','))

    # Parse target time
    target_time = None
    if args.time:
        try:
            target_time = _parse_iso_datetime(args.time)
        except ValueError:
            print(f"Error: invalid time format: {args.time}", file=sys.stderr)
            sys.exit(1)

    # Load and convert each input file
    all_messages = []
    all_headers = {}  # Merged RINEX header params from all input files

    for input_file in args.input:
        print(f"Loading {input_file}...", file=sys.stderr)

        # Parse header for iono/UTC parameters
        try:
            hdr = parse_rinex_header(input_file)
            for key, val in parse_rinex4_records(input_file).items():
                hdr.setdefault(key, val)
            all_headers.update(hdr)
        except Exception as e:
            print(f"  Warning: failed to parse header: {e}", file=sys.stderr)

        try:
            nav = load_rinex_nav(
                input_file,
                systems=systems,
                best_only=not args.all_epochs,
                target_time=target_time,
                max_age_hours=args.max_age,
            )
        except Exception as e:
            print(f"  Error: {e}", file=sys.stderr)
            continue

        svs = list(nav.keys())
        all_times = sorted({ep for recs in nav.values() for ep, _ in recs})
        print(f"  Loaded satellites: {len(svs)}, epochs: {len(all_times)}", file=sys.stderr)
        if all_times:
            print(f"  Time range: {all_times[0].isoformat()} to {all_times[-1].isoformat()}",
                  file=sys.stderr)
        if target_time is not None:
            print(f"  Target time: {target_time.isoformat()}", file=sys.stderr)

        if not svs or not all_times:
            print("  No satellite data found, skipping.", file=sys.stderr)
            continue

        if args.all_epochs:
            for sv_label, prefix, sv_id in _supported_svs(nav, systems):
                sentinel = 'X' if prefix == 'R' else 'sqrtA'

                for epoch_time, raw_fields in nav[sv_label]:
                    if (sentinel not in raw_fields
                            or not _is_valid_sentinel(sentinel, raw_fields[sentinel])):
                        continue
                    epoch_vals = {
                        var: (0.0 if not math.isfinite(val) else val)
                        for var, val in raw_fields.items()
                    }
                    try:
                        ubx_msg = _encode_eph_message(prefix, sv_id, epoch_vals, epoch_time)
                        all_messages.append((sv_label, ubx_msg, epoch_time, epoch_vals))
                    except (ValueError, OverflowError, struct.error) as e:
                        if args.verbose:
                            print(f"  Warning: {sv_label} @ {epoch_time}: {e}",
                                  file=sys.stderr)
        else:
            msgs = convert_rinex(nav, target_time, args.max_age, systems)
            all_messages.extend(msgs)

    if not all_messages:
        print("No ephemeris data converted.", file=sys.stderr)
        sys.exit(1)

    # Collect health values per system from converted EPH messages
    gps_health = {}
    qzss_health = {}
    for sv_label, ubx_msg, epoch_time, epoch_vals in all_messages:
        parsed = parse_sv_label(sv_label)
        if parsed is None:
            continue
        prefix, sv_num = parsed
        health_val = int(epoch_vals.get('health', 0))
        if prefix == 'G':
            gps_health[sv_num] = health_val
        elif prefix == 'J':
            qzss_health[sv_num] = health_val

    # Build supplementary messages (HEALTH)
    extra_messages = []
    if gps_health:
        extra_messages.append(('GPS-HEALTH', build_mga_gps_health(gps_health)))
        unhealthy = {sv: h for sv, h in gps_health.items() if h != 0}
        if args.verbose:
            if unhealthy:
                print(f"  GPS health: {len(unhealthy)} unhealthy: "
                      f"{', '.join(f'G{sv:02d}={h}' for sv, h in sorted(unhealthy.items()))}",
                      file=sys.stderr)
            else:
                print(f"  GPS health: all {len(gps_health)} healthy", file=sys.stderr)
    if qzss_health:
        extra_messages.append(('QZSS-HEALTH', build_mga_qzss_health(qzss_health)))
        # QZSS L1C/A and L1C/B are mutually exclusive (IS-QZSS-PNT-004 4.1.2.7);
        # one of bits 0x01 (L1C/B) or 0x10 (L1C/A) is normally set for the
        # non-transmitting signal.  Only flag as unhealthy if other bits are set:
        # 0x20=L1, 0x08=L2, 0x04=L5, 0x02=L1C.
        unhealthy = {sv: h for sv, h in qzss_health.items() if h & 0x2E}
        if args.verbose:
            if unhealthy:
                print(f"  QZSS health: {len(unhealthy)} unhealthy: "
                      f"{', '.join(f'J{sv:02d}={h}' for sv, h in sorted(unhealthy.items()))}",
                      file=sys.stderr)
            else:
                print(f"  QZSS health: all {len(qzss_health)} healthy", file=sys.stderr)

    # Build IONO message from RINEX header (Klobuchar parameters)
    if 'GPSA' in all_headers and 'GPSB' in all_headers and 'GPS' in systems:
        extra_messages.append(('GPS-IONO', build_mga_gps_iono(
            all_headers['GPSA'], all_headers['GPSB'])))
        if args.verbose:
            print(f"  GPS iono: alpha={all_headers['GPSA']}", file=sys.stderr)

    # Build UTC message from RINEX header (GPS-UTC time correction)
    if 'GPUT' in all_headers and 'LEAP' in all_headers and 'GPS' in systems:
        extra_messages.append(('GPS-UTC', build_mga_gps_utc(
            all_headers['GPUT'], all_headers['LEAP'], all_headers.get('LEAP_FUTURE'))))
        if args.verbose:
            gput = all_headers['GPUT']
            print(f"  GPS UTC: a0={gput['a0']:.4e} tot={gput['tot']} "
                  f"wnt={gput['wnt']} leap={all_headers['LEAP']}",
                  file=sys.stderr)

    # Build GLONASS time offset message
    if 'GLO' in systems and any(m[0][0] == 'R' for m in all_messages):
        glut = all_headers.get('GLUT')
        glgp = all_headers.get('GLGP')
        if glut or glgp:
            # Use latest GLONASS epoch for day number
            glo_epochs = [t for s, _, t, _ in all_messages if s[0] == 'R']
            latest_glo = max(glo_epochs) if glo_epochs else None
            extra_messages.append(('GLO-TIMEOFFSET',
                build_mga_glo_timeoffset(glut, glgp, latest_glo)))
            if args.verbose:
                parts = []
                if glut:
                    parts.append(f"tauC={glut['a0']:.4e}")
                if glgp:
                    parts.append(f"tauGps={glgp['a0']:.4e}")
                print(f"  GLO timeoffset: {' '.join(parts)}", file=sys.stderr)

    # Build Galileo supplementary messages
    if 'GAL' in systems and any(m[0][0] == 'E' for m in all_messages):
        # GAL-TIMEOFFSET from GAGP (Galileo-GPS time offset)
        gagp = all_headers.get('GAGP')
        if gagp:
            extra_messages.append(('GAL-TIMEOFFSET',
                build_mga_gal_timeoffset(gagp)))
            if args.verbose:
                print(f"  GAL timeoffset: a0G={gagp['a0']:.4e} "
                      f"a1G={gagp['a1']:.4e}", file=sys.stderr)

        # GAL-UTC from GAUT (Galileo-UTC time correction)
        gaut = all_headers.get('GAUT')
        if gaut and 'LEAP' in all_headers:
            extra_messages.append(('GAL-UTC',
                build_mga_gal_utc(gaut, all_headers['LEAP'], all_headers.get('LEAP_FUTURE'))))
            if args.verbose:
                print(f"  GAL UTC: a0={gaut['a0']:.4e} tot={gaut['tot']} "
                      f"wnt={gaut['wnt']} leap={all_headers['LEAP']}",
                      file=sys.stderr)

    # Build BeiDou UTC only when BeiDou ephemerides were selected.
    if 'BDUT' in all_headers and 'LEAP' in all_headers and any(
            m[0][0] == 'C' for m in all_messages):
        bdut = all_headers['BDUT']
        extra_messages.append(('BDS-UTC', build_mga_bds_utc(
            bdut, all_headers['LEAP'], all_headers.get('LEAP_FUTURE'))))
        if args.verbose:
            print(f"  BDS UTC: a0={bdut['a0']:.4e} wnt={bdut['wnt']} "
                  f"BDT-UTC={all_headers['LEAP'] - BDT_GPST_OFFSET_SECONDS}",
                  file=sys.stderr)

    # Write output: EPH messages first, then supplementary (HEALTH, IONO, UTC)
    with open(args.output, 'wb') as f:
        for sv_label, ubx_msg, epoch_time, epoch_vals in all_messages:
            f.write(ubx_msg)
        for name, ubx_msg in extra_messages:
            f.write(ubx_msg)

    total_bytes = (sum(len(m[1]) for m in all_messages)
                   + sum(len(m[1]) for m in extra_messages))
    unique_svs = sorted(set(m[0] for m in all_messages))

    msg_count = len(all_messages) + len(extra_messages)
    print(f"\nConverted {msg_count} messages for {len(unique_svs)} satellites "
          f"({total_bytes} bytes) to {args.output}", file=sys.stderr)
    if extra_messages:
        names = [name for name, _ in extra_messages]
        print(f"  Including: {', '.join(names)}", file=sys.stderr)

    if args.verbose:
        # Separate systems for different column formats
        gps_msgs = [(s, m, t, v) for s, m, t, v in all_messages if s[0] in 'GJ']
        glo_msgs = [(s, m, t, v) for s, m, t, v in all_messages if s[0] == 'R']
        gal_msgs = [(s, m, t, v) for s, m, t, v in all_messages if s[0] == 'E']
        bds_msgs = [(s, m, t, v) for s, m, t, v in all_messages if s[0] == 'C']

        if gps_msgs:
            print(f"\n{'SV':>4s} {'Epoch':>24s} {'IODC':>5s} {'Toe':>7s} "
                  f"{'sqrtA':>11s} {'e':>12s}", file=sys.stderr)
            print("-" * 70, file=sys.stderr)
            for sv_label, ubx_msg, epoch_time, epoch_vals in gps_msgs:
                print(f"{sv_label:>4s} {str(epoch_time):>24s} "
                      f"{int(epoch_vals.get('IODC', 0)):5d} "
                      f"{epoch_vals.get('Toe', 0):7.0f} "
                      f"{epoch_vals.get('sqrtA', 0):11.4f} "
                      f"{epoch_vals.get('Eccentricity', 0):12.10f}",
                      file=sys.stderr)

        if gal_msgs:
            print(f"\n{'SV':>4s} {'Epoch':>24s} {'IODnav':>6s} {'Toe':>7s} "
                  f"{'sqrtA':>11s} {'e':>12s}", file=sys.stderr)
            print("-" * 71, file=sys.stderr)
            for sv_label, ubx_msg, epoch_time, epoch_vals in gal_msgs:
                print(f"{sv_label:>4s} {str(epoch_time):>24s} "
                      f"{int(epoch_vals.get('IODnav', 0)):6d} "
                      f"{epoch_vals.get('Toe', 0):7.0f} "
                      f"{epoch_vals.get('sqrtA', 0):11.4f} "
                      f"{epoch_vals.get('Eccentricity', 0):12.10f}",
                      file=sys.stderr)

        if bds_msgs:
            print(f"\n{'SV':>4s} {'Epoch':>24s} {'AODE':>5s} {'Toe':>7s} "
                  f"{'sqrtA':>11s} {'e':>12s}", file=sys.stderr)
            print("-" * 70, file=sys.stderr)
            for sv_label, ubx_msg, epoch_time, epoch_vals in bds_msgs:
                print(f"{sv_label:>4s} {str(epoch_time):>24s} "
                      f"{int(epoch_vals.get('AODE', 0)):5d} "
                      f"{epoch_vals.get('Toe', 0):7.0f} "
                      f"{epoch_vals.get('sqrtA', 0):11.4f} "
                      f"{epoch_vals.get('Eccentricity', 0):12.10f}",
                      file=sys.stderr)

        if glo_msgs:
            print(f"\n{'SV':>4s} {'Epoch':>24s} {'X km':>12s} {'Y km':>12s} "
                  f"{'Z km':>12s} {'tau s':>13s}", file=sys.stderr)
            print("-" * 82, file=sys.stderr)
            for sv_label, ubx_msg, epoch_time, epoch_vals in glo_msgs:
                print(f"{sv_label:>4s} {str(epoch_time):>24s} "
                      f"{epoch_vals.get('X', 0)/1000:12.3f} "
                      f"{epoch_vals.get('Y', 0)/1000:12.3f} "
                      f"{epoch_vals.get('Z', 0)/1000:12.3f} "
                      f"{-epoch_vals.get('SVclockBias', 0):13.7e}",
                      file=sys.stderr)

    # Print output filename to stdout (for scripting)
    print(args.output)


if __name__ == '__main__':
    main()
