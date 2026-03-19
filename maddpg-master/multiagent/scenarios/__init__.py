import importlib.util
import os.path as osp
import sys


def load(name):
    pathname = osp.join(osp.dirname(__file__), name)
    module_name = "multiagent.scenarios._loaded_{}".format(osp.splitext(name)[0])
    spec = importlib.util.spec_from_file_location(module_name, pathname)
    if spec is None or spec.loader is None:
        raise ImportError("Cannot load scenario module from {}".format(pathname))
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module
