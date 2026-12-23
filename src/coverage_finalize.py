import io
import json
import os
import sys

FAIL_UNDER_EXIT_CODE = 2
NO_DATA_WARNING = "\nWARNING: Failed to generate report: No data to report.\n\n"


def check_fail_under(total, fail_under, cov):
    precision = getattr(cov.config, "precision", 0)
    try:
        from coverage.results import should_fail_under

        return not should_fail_under(total, fail_under, precision), precision
    except Exception:
        return total >= fail_under, precision


def main():
    payload = json.loads(sys.stdin.read())
    data_files = payload.get("data_files", [])
    append = bool(payload.get("append", False))
    rcfile = payload.get("rcfile")
    reports = payload.get("reports", [])
    raw_fail_under = payload.get("fail_under")
    raw_precision = payload.get("precision")

    precision = None
    if raw_precision is not None:
        try:
            precision = int(raw_precision)
        except (TypeError, ValueError):
            sys.stderr.write(f"invalid --cov-precision value: {raw_precision!r}\n")
            return 1

    fail_under = None
    if raw_fail_under is not None:
        try:
            fail_under = float(raw_fail_under)
        except ValueError:
            sys.stderr.write(f"invalid --cov-fail-under value: {raw_fail_under!r}\n")
            return 1

    try:
        import coverage
        try:
            from coverage.exceptions import NoDataError
        except Exception:
            try:
                from coverage.misc import NoDataError
            except Exception:
                class NoDataError(Exception):
                    pass
    except Exception as exc:
        sys.stderr.write(f"failed to import coverage: {exc}\n")
        return 1

    config_file = rcfile if rcfile else True
    try:
        # Do not pass data_file so coverage resolves COVERAGE_FILE / rcfile data_file itself.
        cov = coverage.Coverage(config_file=config_file)
        if precision is not None:
            cov.config.precision = precision
        if append and os.path.exists(cov.config.data_file):
            cov.load()
        cov.combine(data_paths=data_files, strict=True, keep=False)
        cov.save()
    except NoDataError:
        sys.stdout.write(NO_DATA_WARNING)
        return 0
    except Exception as exc:
        sys.stderr.write(f"coverage combine failed: {exc}\n")
        return 1

    if fail_under is None:
        cfg_fail_under = getattr(cov.config, "fail_under", 0)
        try:
            if cfg_fail_under is not None and float(cfg_fail_under) > 0:
                fail_under = float(cfg_fail_under)
        except (TypeError, ValueError):
            pass

    passed_threshold = True
    checked_fail_under = False

    for spec in reports:
        kind = spec["kind"]
        target = spec.get("target")
        try:
            if kind in ("term", "term-missing"):
                kwargs = {"file": sys.stdout}
                if kind == "term-missing":
                    kwargs["show_missing"] = True
                if target == "skip-covered":
                    kwargs["skip_covered"] = True
                if precision is not None:
                    kwargs["precision"] = precision
                total = cov.report(**kwargs)
                if fail_under is not None:
                    checked_fail_under = True
                    ok, precision_digits = check_fail_under(total, fail_under, cov)
                    if not ok:
                        passed_threshold = False
                        sys.stdout.write(
                            f"Coverage failure: total of {total:.{precision_digits}f} is less than fail-under={fail_under:.2f}\n"
                        )
            elif kind in ("markdown", "markdown-append"):
                report_path = target or "coverage.md"
                mode = "a" if kind == "markdown-append" else "w"
                kwargs = {"output_format": "markdown"}
                if precision is not None:
                    kwargs["precision"] = precision
                with open(report_path, mode, encoding="utf-8") as fh:
                    kwargs["file"] = fh
                    total = cov.report(**kwargs)
                if fail_under is not None:
                    checked_fail_under = True
                    ok, precision_digits = check_fail_under(total, fail_under, cov)
                    if not ok:
                        passed_threshold = False
                        sys.stdout.write(
                            f"Coverage failure: total of {total:.{precision_digits}f} is less than fail-under={fail_under:.2f}\n"
                        )
            elif kind == "xml":
                kwargs = {"outfile": target} if target else {}
                cov.xml_report(**kwargs)
            elif kind == "html":
                kwargs = {"directory": target} if target else {}
                if precision is not None:
                    kwargs["precision"] = precision
                cov.html_report(**kwargs)
            elif kind == "json":
                kwargs = {"outfile": target} if target else {}
                cov.json_report(**kwargs)
            elif kind == "lcov":
                kwargs = {"outfile": target} if target else {}
                cov.lcov_report(**kwargs)
            elif kind == "annotate":
                kwargs = {"directory": target} if target else {}
                cov.annotate(**kwargs)
        except NoDataError:
            sys.stdout.write(NO_DATA_WARNING)
            return 0
        except Exception as exc:
            sys.stderr.write(f"coverage {kind} failed: {exc}\n")
            return 1

    if fail_under is not None and not checked_fail_under:
        buf = io.StringIO()
        try:
            kwargs = {"file": buf}
            if precision is not None:
                kwargs["precision"] = precision
            total = cov.report(**kwargs)
        except NoDataError:
            sys.stdout.write(NO_DATA_WARNING)
            return 0
        except Exception as exc:
            sys.stderr.write(f"failed to check coverage threshold: {exc}\n")
            return 1
        ok, precision_digits = check_fail_under(total, fail_under, cov)
        if not ok:
            text = buf.getvalue()
            if text.strip():
                sys.stdout.write(text)
            sys.stdout.write(
                f"Coverage failure: total of {total:.{precision_digits}f} is less than fail-under={fail_under:.2f}\n"
            )
            passed_threshold = False

    return 0 if passed_threshold else FAIL_UNDER_EXIT_CODE


if __name__ == "__main__":
    sys.exit(main())
