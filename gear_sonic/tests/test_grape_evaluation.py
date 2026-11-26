"""Protect strict real feedback while handling small MuJoCo limit residuals."""
import time
from types import SimpleNamespace

import numpy as np
import pytest

from gear_sonic.devices.inspire.adapter import InspireAdapter
from gear_sonic.utils.hand_control.interface import EffectorError
from gear_sonic.utils.hand_control.registry import deployment


@pytest.mark.parametrize('mode', ['sim_shared','real'])
@pytest.mark.parametrize('residual', [0.,-.00082,-.00336,-.0099,-.0101,float('nan')])
def test_feedback_projection_is_bounded_auditable_and_simulation_only(mode,residual):
    measured=np.zeros(6);measured[0]=residual
    backend=SimpleNamespace(read_state=lambda:SimpleNamespace(left_position=measured.copy(),right_position=measured.copy(),
                            received_monotonic_ns=time.monotonic_ns(),error=None))
    adapter=InspireAdapter(deployment('inspire',mode),backend=backend)
    adapter._connected=True
    state=adapter.get_state()
    projected=mode=='sim_shared' and np.isfinite(residual) and -.01<=residual<0
    valid=residual==0 or projected
    if valid:
        state.require_fresh(time.monotonic_ns(),adapter.description)
        assert state.values['left'][0]==0
    else:
        with pytest.raises(EffectorError):state.require_fresh(time.monotonic_ns(),adapter.description)
    if projected:
        assert adapter.sim_feedback_projection_count==2
        assert adapter.sim_feedback_max_projection_rad==pytest.approx(abs(residual))
        assert adapter.raw_feedback_values['left'][0]==residual
    else:assert adapter.sim_feedback_projection_count==0


def test_ordered_success_rejects_ballistic_supported_and_nonopposing_lifts():
    from gear_sonic.devices.inspire.grape_metrics import stages
    t=np.arange(0,10,.02);zero=np.zeros(len(t),bool);one=~zero
    kwargs=dict(touch=one,pinch=(t>=2)&(t<=4),supported=zero.copy(),table=(t>=5),
                bottom=np.where((t>=2)&(t<=4),.8,.72),baseline=.72,speed=np.zeros(len(t)),
                hand_contact=t<5,palm_distance=np.where(t<7,.1,0),hand_error=np.zeros(len(t)),fall=zero)
    success=stages(t,**kwargs)
    assert success['full'] and success['events_s']['return'][0]>=7
    assert not stages(t,**(kwargs|{'pinch':zero}))['lift']
    assert not stages(t,**(kwargs|{'supported':one}))['lift']
    assert not stages(t,**(kwargs|{'bottom':np.where((t>=2)&(t<2.5),.9,.72)}))['lift']
    assert not stages(t,**(kwargs|{'hand_contact':one}))['replace']
    assert not stages(t,**(kwargs|{'fall':t>9}))['full']


def test_lift_continuity_does_not_bridge_recording_gaps():
    from gear_sonic.devices.inspire.grape_metrics import sustained
    t=np.r_[np.arange(0,.6,.02),np.arange(2,2.6,.02)]
    assert sustained(t,np.ones(len(t),bool),1.) is None


def test_cleanup_failure_does_not_erase_a_complete_task_window():
    from gear_sonic.devices.inspire.grape_metrics import window_is_complete
    report={'trial':{'duration_s':30},'complete':False,'vla_report':{'frames_sent':1500,
        'stream_start_monotonic_ns':1_000_000_000,'stream_end_monotonic_ns':31_000_000_000,
        'error':'soft limit error during cleanup'}}
    assert window_is_complete(report)
    report['vla_report'].pop('stream_end_monotonic_ns')
    report['vla_report']['frames_sent']=500
    assert not window_is_complete(report)
