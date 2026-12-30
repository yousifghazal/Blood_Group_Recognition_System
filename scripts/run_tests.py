"""Run both test files in parallel and save the evidence used by the reports."""
import datetime as dt
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

import _common

out = _common.REPORTS_DIR / "testing"
out.mkdir(parents=True, exist_ok=True)
root = _common.REPORTS_DIR.parent
jobs = {n: subprocess.Popen([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", f"tests/{n}.py", f"--junitxml={out / n}.xml"],
                            cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for n in ("test_pipeline", "test_app")}
for n, p in jobs.items():
    print(p.communicate()[0][-1500:])
cases = []
for n in jobs:
    for c in ET.parse(out / f"{n}.xml").iter("testcase"):
        kinds = {x.tag for x in c}
        cases.append(dict(file=n, name=c.get("name"), seconds=float(c.get("time")),
                          status="Failed" if kinds & {"failure", "error"} else "Skipped" if "skipped" in kinds else "Passed"))
count = lambda s: sum(c["status"] == s for c in cases)
_common.save_json("testing/test_summary.json", dict(date=dt.date.today().isoformat(), python=platform.python_version(), platform=platform.platform(),
                  passed=count("Passed"), failed=count("Failed"), skipped=count("Skipped"), cases=cases))
print({s: count(s) for s in ("Passed", "Failed", "Skipped")})
sys.exit(1 if count("Failed") else 0)
