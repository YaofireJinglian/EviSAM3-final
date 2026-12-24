import copy

_datasets_registry = {}
_wrappers_registry = {}


def register(name):
    def decorator(cls):
        _datasets_registry[name] = cls
        return cls
    return decorator


def register_wrapper(name):
    def decorator(cls):
        _wrappers_registry[name] = cls
        return cls
    return decorator


def make(spec, args=None):
    if args is not None:
        spec_args = copy.deepcopy(spec.get('args', {}))
        spec_args.update(args)
    else:
        spec_args = spec.get('args', {})

    name = spec['name']
    if name in _datasets_registry:
        return _datasets_registry[name](**spec_args)
    elif name in _wrappers_registry:
        return _wrappers_registry[name](**spec_args)
    else:
        raise ValueError(f'Unknown dataset or wrapper: {name}')


from .rrsisd_refer import RRSISDReferDataset
from .rrsisd_wrapper import RRSISDTrainWrapper, RRSISDValWrapper
from .refsegrs_refer import RefSegRSReferDataset
