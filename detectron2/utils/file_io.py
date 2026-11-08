from iopath.common.file_io import HTTPURLHandler, PathManager as PathManagerBase
PathManager = PathManagerBase()
PathManager.register_handler(HTTPURLHandler())
