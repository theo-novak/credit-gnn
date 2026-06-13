"""Exec the extracted dashboard Python under a tiny streamlit stub (offline render check)."""
import sys
import types



class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def __getattr__(self, name):
        # column/container methods like .metric(), .write(), .plotly_chart() are no-ops
        return lambda *a, **k: None


class _St(types.ModuleType):
    def __init__(self):
        super().__init__("streamlit")

    def __getattr__(self, name):
        # attribute (not called) containers like st.sidebar must BE context managers
        if name == "sidebar":
            return _Ctx()

        def f(*a, **k):
            # widgets return a sensible default
            if name == "slider":
                return a[2] if len(a) > 2 else (a[1] if len(a) > 1 else 0)
            if name == "selectbox":
                return a[1][0] if len(a) > 1 and a[1] else None
            if name in ("columns",):
                return [_Ctx() for _ in range(a[0] if a else 3)]
            if name in ("tabs",):
                return [_Ctx() for _ in range(len(a[0]))]
            if name in ("sidebar", "container", "expander", "spinner"):
                return _Ctx()
            return None
        return f


st = _St()
sys.modules["streamlit"] = st

src = open("_check_app.py", encoding="utf-8").read()
exec(compile(src, "dashboard_app.py", "exec"), {"__name__": "__main__"})
print("dashboard python executed cleanly")
