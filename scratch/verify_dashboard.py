import re
import os
import json

dashboard_dir = os.path.join(os.getcwd(), 'phase10_dashboard')
index_path = os.path.join(dashboard_dir, 'index.html')
script_path = os.path.join(dashboard_dir, 'script.js')
styles_path = os.path.join(dashboard_dir, 'styles.css')
json_path = os.path.join(dashboard_dir, 'benchmark_results.json')

with open(index_path, 'r', encoding='utf-8') as f:
    html = f.read()

with open(script_path, 'r', encoding='utf-8') as f:
    js = f.read()

with open(styles_path, 'r', encoding='utf-8') as f:
    css = f.read()

with open(json_path, 'r', encoding='utf-8') as f:
    benchmark_data = json.load(f)

print("[PASS] benchmark_results.json loaded successfully. Schema keys:", list(benchmark_data.keys()))

required_ids = [
    'section-executive', 'section-architecture', 'section-v2v-telemetry',
    'section-ai-trajectory', 'section-ai-vs-ttc', 'section-safety-fusion',
    'section-v2p-safety', 'section-v2i-benchmarks', 'section-trials-table',
    'metaTotalTrials', 'metaSimRuns', 'kpiBaseTravelTime', 'kpiV2iTravelTime',
    'kpiTravelTimeDelta', 'kpiTravelTimeReduction', 'kpiBaseSignalWait',
    'kpiV2iSignalWait', 'kpiSignalWaitDelta', 'kpiSignalWaitReduction',
    'kpiBaseClearance', 'kpiV2iClearance', 'kpiBaseStops', 'kpiV2iStops',
    'kpiPreemptionDelay', 'effTravelVal', 'effTravelPct', 'effWaitVal',
    'effWaitPct', 'effClearVal', 'effStopsVal', 'mainComparisonChart',
    'trialTravelTimeChart', 'trialSignalWaitChart', 'aiVsTtcChart',
    'trajectoryCanvas', 'pedestrianCanvas', 'trialsTableBody', 'tableFilterInput',
    'reloadBtn', 'jsonFileInput', 'presentationBtn', 'fullscreenBtn',
    'fileNoticeBanner', 'errorPanel', 'mainDashboardContent'
]

missing_ids = [i for i in required_ids if f'id="{i}"' not in html]
if missing_ids:
    print(f"[FAIL] Missing IDs in index.html: {missing_ids}")
else:
    print(f"[PASS] All {len(required_ids)} required IDs present in index.html.")

# Verify Header text
assert "TRIPLE-LAYER V2X (V2V + V2I + V2P)" in html, "Missing Triple-Layer V2X badge"
assert "299 / 299 Passing" in html, "Missing 299 / 299 Passing chip"
assert "V2P IMPLEMENTATION METRICS" in html, "Missing V2P IMPLEMENTATION METRICS"
assert "160 px" in html, "Missing 160 px"
assert "10 Hz" in html, "Missing 10 Hz"
assert "15 ms" in html, "Missing 15 ms"
assert "1.50 s" in html, "Missing 1.50 s"
assert "VEHICLE-TO-PEDESTRIAN (V2P) COLLISION AVOIDANCE" in html.upper(), "Missing V2P section header"
assert "renderPedestrianCanvas" in js, "Missing renderPedestrianCanvas in script.js"
assert "pedestrianCanvas" in html, "Missing pedestrianCanvas in index.html"
assert "v2p-summary-strip" in css, "Missing v2p-summary-strip in styles.css"

# Verify Authentic V2I benchmark data invariance
assert benchmark_data['summary']['total_trials'] == 10
assert round(benchmark_data['summary']['travel_time']['baseline']['mean'], 2) == 11.35
assert round(benchmark_data['summary']['travel_time']['v2i']['mean'], 2) == 8.65
assert round(benchmark_data['summary']['signal_wait_time']['baseline']['mean'], 2) == 4.97
assert round(benchmark_data['summary']['signal_wait_time']['v2i']['mean'], 2) == 2.27
assert round(benchmark_data['summary']['clearance_time']['baseline']['mean'], 2) == 1.73
assert round(benchmark_data['summary']['clearance_time']['v2i']['mean'], 2) == 1.73

print("[PASS] All verification assertions passed!")
