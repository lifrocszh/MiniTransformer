import contextlib
import io
import traceback


def run_code_with_tests(code: str, test_code: str) -> tuple[bool, str]:
    namespace: dict = {}
    buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(buffer):
            exec(code, namespace, namespace)
            exec(test_code, namespace, namespace)
        return True, buffer.getvalue()
    except Exception:
        return False, traceback.format_exc()
