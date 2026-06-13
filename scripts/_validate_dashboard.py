"""Validate dashboard.html: extract JS region + Python and check both."""
import re
import pathlib

BT = chr(96)  # backtick
html = pathlib.Path("dashboard.html").read_text(encoding="utf-8")

m = re.search(r"stlite\.mount\(.*?</script>", html, re.S)
js = m.group(0).replace("</script>", "")
n_bt = js.count(BT)
print("backtick count in JS region:", n_bt, "(must be exactly 2)")
pathlib.Path("_check.js").write_text(js, encoding="utf-8")

pm = re.search(r'"app.py":\s*' + BT + r"(.*?)" + BT + r"\s*\}", html, re.S)
py = pm.group(1)
print("python chars:", len(py))
print("backticks inside python:", py.count(BT), "(must be 0)")
pathlib.Path("_check_app.py").write_text(py, encoding="utf-8")
