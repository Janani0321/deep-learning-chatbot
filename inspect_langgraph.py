import importlib, inspect
try:
    m = importlib.import_module("langgraph.types")
    print("langgraph.types members:\n")
    print(sorted([name for name in dir(m) if not name.startswith('_')]))
    print("\n--- source head ---\n")
    print("\n".join(inspect.getsource(m).splitlines()[:80]))
except Exception as e:
    print("Error inspecting langgraph.types:", e)
