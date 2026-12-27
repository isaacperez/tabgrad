import { pythonTensorDeviceSource } from "./python-tensor-device.mjs";

/** Compare empty metadata without observing its potentially enormous outer list. */
export function pythonViewMetadataChecks(oracle, device = "cpu") {
  if (!Array.isArray(oracle.emptyViewMetadataCases) || oracle.emptyViewMetadataCases.length !== 24) {
    throw new Error("Missing native empty-view metadata cases");
  }
  const cases = oracle.emptyViewMetadataCases.map(fixture => ({
    ...fixture, source: pythonTensorDeviceSource(fixture.source, device),
    metadata: device === "cpu" ? fixture.metadata
      : fixture.metadata.with(5, "device(type='webgpu')").with(6, device).with(7, device),
  }));
  return `
import torch, json, gc
def check_empty_view_metadata() -> None:
    session = torch._runtime_session
    for case in json.loads(${JSON.stringify(JSON.stringify(cases))}):
        before = session.diagnostics()
        namespace = {'torch': torch}
        exec(case['source'], namespace)
        result, base = namespace['result'], namespace['base']
        assert result is not base
        assert ${oracle.metadataExpression} == case['metadata'], case['name']
        assert result.shape.numel() == case['numel'] == 0, case['name']
        after = session.diagnostics()
        assert after.kernelCalls == before.kernelCalls
        assert after.hostToWasmCopies == before.hostToWasmCopies
        assert after.liveAllocationBytes == before.liveAllocationBytes
        assert after.liveOperationRecords == before.liveOperationRecords
        assert after.liveTensorHandles == before.liveTensorHandles + 2
        if ${device === "webgpu" ? "True" : "False"}:
            for field in ['kernelCalls', 'uploadBytes', 'readbackBytes',
                          'ownedBufferBytes', 'pendingSubmissions']:
                assert getattr(after.webgpu, field) == getattr(before.webgpu, field)
        del namespace, base
        gc.collect()
        assert result.view(-1).tolist() == []
        del result
        gc.collect()
        assert session.diagnostics().liveTensorHandles == before.liveTensorHandles
        assert session.diagnostics().liveTensorValues == before.liveTensorValues
check_empty_view_metadata()
del check_empty_view_metadata
`;
}

/** Protect frontend types, runtime error order and rejection without publication. */
export function pythonViewBoundaryChecks(device = "cpu") {
  return `
import torch, gc, weakref
from pyodide.ffi import JsException
from typing import NoReturn as _ViewNoReturn
_view_coercion_events: list[str] = []
class _ViewCustomInt(int):
    def __float__(self) -> _ViewNoReturn:
        _view_coercion_events.append('float')
        raise AssertionError('custom coercion')
class _ViewCustomList(list):
    def __iter__(self) -> _ViewNoReturn:
        _view_coercion_events.append('iterate')
        raise AssertionError('custom iteration')
class _ViewCustomTuple(tuple): pass
class _ViewCustomIndex:
    def __index__(self) -> _ViewNoReturn:
        _view_coercion_events.append('index')
        raise AssertionError('custom index')
def check_view_boundaries() -> None:
    _view_coercion_events.clear()
    source = torch.tensor([], dtype=torch.float32, device=${JSON.stringify(device)})
    type_errors = ['source.view()', 'source.view(True)', 'source.view(0.0)',
        'source.view(_ViewCustomInt(0))', 'source.view(_ViewCustomList([0]))',
        'source.view(_ViewCustomTuple((0,)))', 'source.view(_ViewCustomIndex())',
        'source.view([0, 1.0])', 'source.view(shape=(0,))', 'source.view(torch.float32)']
    shape_errors = ['source.view(2**53, 0)', 'source.view(0, 2**53 + 1)',
        'source.view(10**1000, 0)', 'source.view(-10**1000, 0)',
        'source.view(-2**53, 0)', 'source.view(-2, 0)', 'source.view(-1, -1)',
        'source.view(0, -1)', 'source.view(())', 'source.view(1)']
    before = torch._runtime_session.diagnostics()
    for expressions, expected in [(type_errors, TypeError), (shape_errors, RuntimeError)]:
        for expression in expressions:
            try: eval(expression)
            except expected as error:
                if expected is RuntimeError:
                    assert isinstance(error.__cause__, JsException)
                    assert error.__cause__.js_error.code == 'INVALID_SHAPE'
            else: raise AssertionError(expression)
            after = torch._runtime_session.diagnostics()
            for field in ['liveTensorHandles', 'liveTensorValues', 'liveOperationRecords',
                          'liveDerivativeNodes', 'liveSavedValues', 'kernelCalls',
                          'hostToWasmCopies', 'liveAllocationBytes']:
                assert getattr(after, field) == getattr(before, field), (expression, field)
            if ${device === "webgpu" ? "True" : "False"}:
                for field in ['kernelCalls', 'uploadBytes', 'readbackBytes',
                              'ownedBufferBytes', 'pendingSubmissions']:
                    assert getattr(after.webgpu, field) == getattr(before.webgpu, field)
    assert _view_coercion_events == []
    source._handle.close()
    for expression in type_errors:
        try: eval(expression)
        except TypeError: pass
        else: raise AssertionError(expression)
    for expression in shape_errors + ['source.view(2**53 - 1, 0)']:
        try: eval(expression)
        except JsException as error: assert error.js_error.code == 'CLOSED_TENSOR'
        else: raise AssertionError(expression)
    assert _view_coercion_events == []
check_view_boundaries()
del check_view_boundaries, _ViewCustomInt, _ViewCustomList, _ViewCustomTuple
del _ViewCustomIndex, _ViewNoReturn, _view_coercion_events
gc.collect()

def _invalid_view(owner: str) -> tuple[weakref.ReferenceType[torch.Tensor], object]:
    x = torch.tensor([1., 2.], dtype=torch.float32, device=${JSON.stringify(device)})
    product = x * x
    try:
        product.view(3)
    except RuntimeError as error:
        assert isinstance(error.__cause__, JsException)
        assert error.__cause__.js_error.code == 'INVALID_SHAPE'
        ref = weakref.ref(product)
        if owner == 'exception':
            return ref, error
        if owner == 'alias':
            return ref, product
        return ref, getattr(error, owner) if owner else None
    raise AssertionError('invalid view accepted')

def _check_view_error_owners() -> None:
    enabled = gc.isenabled()
    gc.disable()
    try:
        before = torch._runtime_session.diagnostics()
        for _ in range(8):
            ref, saved = _invalid_view('')
            assert ref() is None, 'discarded view error retained its receiver'
        for owner in ('exception', '__cause__', '__traceback__', 'alias'):
            ref, saved = _invalid_view(owner)
            gc.collect()
            assert ref() is not None, owner
            del saved
            assert ref() is None, owner
        after = torch._runtime_session.diagnostics()
        for field in ('liveTensorHandles', 'liveTensorValues', 'liveOperationRecords'):
            assert getattr(after, field) == getattr(before, field), field
    finally:
        if enabled:
            gc.enable()
_check_view_error_owners()
del _check_view_error_owners, _invalid_view
`;
}
