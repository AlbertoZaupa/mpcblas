from setuptools import setup, Extension
import pybind11
import os

project_root = os.path.abspath(os.path.dirname(__file__))
lib_dir = os.path.join(project_root, "lib")

ext_modules = [
#    Extension(
#        "chol",
#        ["wrapper.cpp"],
#        include_dirs=[pybind11.get_include()],
#        libraries=["cholesky"],
#        library_dirs=["lib"],
#        runtime_library_dirs=[lib_dir],
#        language="c++",
#        extra_compile_args=["-std=c++17", "-O3", "-I", "include"]
#    ),
    Extension(
        "ocp",
        ["test/ocp/pywrapper.cpp"],
        include_dirs=[pybind11.get_include()],
        libraries=["ocp"],
        library_dirs=["lib"],
        runtime_library_dirs=[lib_dir],
        language="c++",
        extra_compile_args=["-std=c++17", "-O3", "-I", "include"]
    ),
]

setup(
    name="cpu_probing",
    ext_modules=ext_modules,
)