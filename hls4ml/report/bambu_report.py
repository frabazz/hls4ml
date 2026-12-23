import glob
import os
import xml.etree.ElementTree as ET

from hls4ml.report.vivado_report import _parse_vivado_power, _parse_vivado_timing_summary


def _parse_sim_results(path):
    """Read the outputs of a simulation, one sample per line."""
    with open(path) as f:
        return [line.split() for line in f]


def _parse_hierarchical_utilization(path):
    """Read the resources of the top module from a hierarchical utilization report without percentages."""
    names = ['TotLUTs', 'LogicLUTs', 'LUTRAMs', 'SRLs', 'FFs', 'RAMB36s', 'RAMB18s']
    with open(path) as f:
        for line in f:
            if '(top)' in line:
                values = [int(cell) for cell in line.replace('|', '').split()[2:]]
                # The URAM column is only there for the devices that have them
                names += ['URAMs', 'DSPs'] if len(values) == 9 else ['DSPs']
                return dict(zip(names, values))
    return None


def _coerce_value(raw):
    if raw is None:
        return None
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return raw
    try:
        return int(raw)
    except (ValueError, TypeError):
        try:
            return float(raw)
        except (ValueError, TypeError):
            return raw


def _parse_result_file(path):
    """Parse a single bambu_results XML file produced by Bambu 2026.06+.

    The reference schema (PandA 2026.06) has root tag ``<application>`` with:
    - meta as root attributes: ``args``, ``version``, ``benchmark``, ``timestamp``
    - ``<resources>`` child: flat attributes per metric (LUTS, REGISTERS, DSPS,
      BRAMS, DRAMS, SLICES, FE, IOPINS, POWER, FREQUENCY, SLACK, DELAY, …).
      Attribute names are vendor-specific (Xilinx has SLICES; NanoXplore has FE).
      Absent when P&R fails (e.g. NanoXplore routing errors) — tolerated.
    - ``<evaluation>`` child (top-level): CYCLES, AREA, PERIOD, FREQUENCY, …
    - ``<timing>`` child: ``<simulation>`` or ``<evaluation>`` sub-element each
      containing ``<run>`` text nodes with per-execution cycle counts.
    - ``<hls_results>`` child: per-function scheduling info (not parsed here).
    """
    tree = ET.parse(path)
    root = tree.getroot()

    meta = {
        'Args': root.attrib.get('args'),
        'Version': root.attrib.get('version'),
        'Timestamp': root.attrib.get('timestamp'),
        'Benchmark': root.attrib.get('benchmark'),
        'File': os.path.basename(path),
    }

    metrics = {}

    # Resource metrics — absent when P&R fails, silently skipped.
    resources = root.find('resources')
    if resources is not None:
        for key, val in resources.attrib.items():
            metrics[key] = _coerce_value(val)

    # Top-level <evaluation> carries CYCLES, AREA, PERIOD, FREQUENCY, … in 2026.06.
    # Use setdefault so <resources> values (FREQUENCY, REGISTERS, …) take precedence
    # when both are present (resources come from synthesis, evaluation may repeat them).
    evaluation = root.find('evaluation')
    if evaluation is not None:
        for key, val in evaluation.attrib.items():
            metrics.setdefault(key, _coerce_value(val))

    # Cycle counts from <timing>/<simulation|evaluation>/<run> text nodes.
    # 2026.06 uses <simulation>; older PandA used <evaluation>; try both.
    timing = root.find('timing')
    if timing is not None:
        timing_node = timing.find('simulation') or timing.find('evaluation')
        if timing_node is not None:
            runs = [_coerce_value(r.text) for r in timing_node.findall('run')]
            if runs:
                metrics['Total cycles'] = sum(runs)
                metrics['Number of executions'] = len(runs)
                metrics['Average execution'] = sum(runs) / len(runs)

    return {'meta': meta, 'metrics': metrics}


def parse_bambu_report(hls_dir, part_family):
    """Parse Bambu result files from ``hls_dir``.

    Parses the ``bambu_results*.xml`` file(s) produced by Bambu 2026.06
    (root ``<application>``, ``<resources>`` attrs, ``<evaluation>`` attrs,
    ``<timing>/<simulation|evaluation>/<run>`` cycle counts).  For Xilinx
    targets, also reads the Vivado implementation, timing and power reports.

    Args:
        hls_dir: directory containing ``bambu_results*.xml`` and, for Xilinx
            targets, the Vivado report tree.
        part_family: ``"Xilinx"`` or ``"NanoXplore"`` (or ``None``).  Controls
            whether Vivado reports are parsed.

    Returns:
        dict with zero or more of the following keys:
        - ``'BambuMetrics'``: dict of resource/timing metrics from the XML
          (e.g. LUTS, REGISTERS, DSPS, CYCLES, Total cycles, …).  Absent
          when no ``bambu_results*.xml`` is found or P&R failed and the
          file contains no ``<resources>`` block (NanoXplore routing errors).
        - ``'CSimResults'``, ``'CosimResults'``: parsed C-sim / RTL-cosim logs.
        - ``'ImplementationReport'``, ``'TimingReport'``, ``'PowerReport'``:
          Vivado reports (Xilinx only).
    """
    result = {}

    # Parse CSim and Cosim
    for key, log in (('CSimResults', 'csim_results.log'), ('CosimResults', 'rtl_cosim_results.log')):
        path = os.path.join(hls_dir, 'tb_data', log)
        if os.path.isfile(path):
            result[key] = _parse_sim_results(path)

    # Parse metrics reported by Bambu
    pattern = os.path.join(hls_dir, 'bambu_results*.xml')
    matches = sorted(glob.glob(pattern))
    if matches:
        parsed = [_parse_result_file(path) for path in matches]
        result['BambuMetrics'] = parsed[-1]['metrics']

    # Parse Vivado reports if target is from Xilinx
    if part_family == 'Xilinx':
        vivado_reports = (
            ('ImplementationReport', 'post_route_util_hier.rpt', _parse_hierarchical_utilization),
            ('TimingReport', 'post_route_timing_summary.rpt', _parse_vivado_timing_summary),
            ('PowerReport', 'post_route_power.rpt', _parse_vivado_power),
        )
        for key, rpt, parse in vivado_reports:
            path = os.path.join(hls_dir, 'vivado_reports', rpt)
            report = parse(path) if os.path.isfile(path) else None
            if report:
                result[key] = report
            else:
                print(f'{key} not found.')

    return result
