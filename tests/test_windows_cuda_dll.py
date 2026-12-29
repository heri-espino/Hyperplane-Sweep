from hyperplane_sweep.eva import windows_dll


def test_conda_dll_directories_are_registered_and_handles_retained(tmp_path, monkeypatch):
    prefix = tmp_path / "conda-env"
    expected = prefix / "Library" / "bin"
    expected.mkdir(parents=True)
    calls = []
    handles = []

    class Handle:
        pass

    def add_dll_directory(path):
        calls.append(path)
        handle = Handle()
        handles.append(handle)
        return handle

    monkeypatch.setattr(windows_dll, "IS_WINDOWS", True)
    monkeypatch.setattr(windows_dll, "_DLL_HANDLES", [])
    monkeypatch.setattr(windows_dll, "_REGISTERED_DIRS", set())
    monkeypatch.setattr(windows_dll.os, "add_dll_directory", add_dll_directory, raising=False)

    first = windows_dll.configure_conda_dll_search(prefix)
    second = windows_dll.configure_conda_dll_search(prefix)

    assert first == (str(expected.resolve()), str(prefix.resolve()))
    assert second == ()
    assert calls == [str(expected.resolve()), str(prefix.resolve())]
    assert windows_dll._DLL_HANDLES == handles


def test_conda_dll_registration_is_noop_off_windows(monkeypatch, tmp_path):
    monkeypatch.setattr(windows_dll, "IS_WINDOWS", False)
    assert windows_dll.configure_conda_dll_search(tmp_path) == ()
