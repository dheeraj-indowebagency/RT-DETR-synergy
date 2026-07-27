import pytest
from collections import defaultdict

from conftest import load_module

workspace = load_module('workspace', 'src/core/workspace.py')
register = workspace.register
extract_schema = workspace.extract_schema
create = workspace.create


class TestRegister:
    def test_register_class(self):
        dct = defaultdict(dict)

        @register(dct)
        class MyModule:
            def __init__(self, x=10, y=20):
                self.x = x
                self.y = y

        assert 'MyModule' in dct
        assert dct['MyModule']['_name'] == 'MyModule'

    def test_register_function(self):
        dct = defaultdict(dict)

        @register(dct)
        def my_func(a, b):
            return a + b

        assert 'my_func' in dct
        assert dct['my_func'](1, 2) == 3

    def test_register_duplicate_raises(self):
        dct = defaultdict(dict)

        @register(dct)
        class DupClass:
            pass

        with pytest.raises(AssertionError):
            @register(dct)
            class DupClass:
                pass

    def test_register_with_force(self):
        dct = defaultdict(dict)

        @register(dct)
        class ForceClass:
            pass

        @register(dct, force=True)
        class ForceClass:
            pass

        assert 'ForceClass' in dct

    def test_register_with_custom_name(self):
        dct = defaultdict(dict)

        @register(dct, name='custom_name')
        class OriginalName:
            def __init__(self):
                pass

        assert 'custom_name' in dct


class TestExtractSchema:
    def test_basic_schema(self):
        class SimpleModule:
            def __init__(self, a, b=10, c='hello'):
                pass

        schema = extract_schema(SimpleModule)
        assert schema['_name'] == 'SimpleModule'
        assert schema['a'] is None
        assert schema['b'] == 10
        assert schema['c'] == 'hello'

    def test_no_defaults(self):
        class NoDefaults:
            def __init__(self, x, y, z):
                pass

        schema = extract_schema(NoDefaults)
        assert schema['x'] is None
        assert schema['y'] is None
        assert schema['z'] is None

    def test_all_defaults(self):
        class AllDefaults:
            def __init__(self, a=1, b=2.0, c='test'):
                pass

        schema = extract_schema(AllDefaults)
        assert schema['a'] == 1
        assert schema['b'] == 2.0
        assert schema['c'] == 'test'

    def test_inject_attribute(self):
        class WithInject:
            __inject__ = ['backbone']

            def __init__(self, backbone=None):
                pass

        schema = extract_schema(WithInject)
        assert schema['_inject'] == ['backbone']

    def test_share_attribute(self):
        class WithShare:
            __share__ = ['num_classes']

            def __init__(self, num_classes=80):
                pass

        schema = extract_schema(WithShare)
        assert schema['_share'] == ['num_classes']

    def test_kwargs_stored(self):
        class WithKwargs:
            def __init__(self, x=1, y=2):
                pass

        schema = extract_schema(WithKwargs)
        assert schema['_kwargs'] == {'x': 1, 'y': 2}


class TestCreate:
    def test_create_nonexistent_raises(self):
        cfg = defaultdict(dict)
        with pytest.raises(ValueError, match='not registered'):
            create('NonExistent', cfg)
