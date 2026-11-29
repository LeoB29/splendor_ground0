from .. import common as _parent
PACKAGE=_parent.PACKAGE+".live"
def __getattr__(name):return getattr(_parent,name)
