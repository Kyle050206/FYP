"""SIT3025 development study. PyCharm and Terminal use the same interpreter.
No arguments or --status reads one small progress snapshot. --continue-approved
waits on the original Task 6 lock, verifies every acceptance check and resumes.
"""
from run_task6 import setup, keep_awake, ROOT, PRIVATE as PILOT, PUBLIC as PILOT_REPORT
import os, sys, fcntl, argparse, json, shutil, time, subprocess, traceback, datetime
from pathlib import Path

WORK=PILOT.parent/'study_v1'
REPORT=PILOT_REPORT.parent/'study_v1'

def read_json(file):
    return json.loads(file.read_text())

def update(phase,**values):
    path=WORK/'controller.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(pid=os.getpid(),updated=datetime.datetime.now().astimezone().isoformat(timespec='seconds'),phase=phase,**values),ensure_ascii=False)+'\n')
    tmp.replace(path)
    print(phase,values,flush=True)

def snapshot():
    def pull(path):
        return read_json(path) if path.is_file() else {}
    def alive(pid):
        if not pid:return False
        try:os.kill(pid,0)
        except OSError:return False
        return True
    info=pull(WORK/'controller.json')
    checkfile=PILOT_REPORT/'approval_all.json'
    total=pull(checkfile).get('cold_fits')
    if total is None:
        total=sum(len(read_json(p)['results']) for p in (PILOT/'cold').glob('i*.json'))
    print(json.dumps(dict(t6=total,t6_evidence=checkfile.exists() and (PILOT_REPORT/'review_manifest.json').is_file(),
         pilot_active=alive(28422),worker_alive=alive(info.get('pid')),controller=info,
         ac='AC Power' in subprocess.check_output(['/usr/bin/pmset','-g','batt'],text=True),
         disk_gib=round(shutil.disk_usage(ROOT).free/2**30,2),
         paused=any((p/'PAUSE').exists() for p in [WORK,PILOT]),
         milestones=[n for n in (7,8,9) if (REPORT/f'task{n}'/'PASS.json').exists()],
         progress=[pull(WORK/f'task{n}_state.json') for n in (7,8,9)]),ensure_ascii=False))

def check_only():
    from week10_f0_study import search as s
    from week10_f0_study import models
    contract=s.study_contract()
    audit=s.verify_design()
    s.reuse(audit,False)
    assert len(set(s.jobs(s.SCOPES)))==10368
    val=s.np.ones((12,48,3,51))
    val[0,2,:,4]=.25
    val[0,12,:,3]=.25
    val[0,47,:,50]=.1
    rows=s.decisions(1,val,{a:[2.,2.,2.] for a in s.LIN})
    assert models.choose(rows,1)==(s.BOOST[0],48,4800)
    for plan in ('draw24','cap1200','cap2400'):
        assert models.choose(rows,1,plan)==(s.BOOST[0],13,100)
    assert 10368*len(s.GRID)==528768 and not contract['holdout_access']
    print('DRY CHECK | 54 encoders, 72 verified pilot sources, 10368 unique keys, tie and cap checks. No fitting.')
    if (PILOT_REPORT/'review_manifest.json').exists():print(s.verify_pilot())

def proceed(workers):
    # Blocking flock is released by the PyCharm runner at exit. No timer or log polling.
    with (PILOT/'manual_run.lock').open('r') as gate:
        update('waiting_for_task6')
        fcntl.flock(gate,fcntl.LOCK_SH)
        if not all((PILOT_REPORT/n).is_file() for n in ('approval_all.json','review_manifest.json')):
            update('task6_incomplete')
            return
        from week10_f0_study import search as s
        proof=s.verify_pilot()
        s.study_contract()
        s.put(WORK/'pilot_verified.json',dict(finished=s.timestamp(),review_hash=s.hashfile(PILOT_REPORT/'review_manifest.json'),approval=proof))
        s.guard()
    with keep_awake():
        from importlib import import_module
        for n in (7,8,9):
            if (s.out(n)/'PASS.json').exists():
                s.verified(n)
                continue
            s.guard()
            if n>7:s.verified(n-1)
            if n==7:
                update('task7_inner_search',workers=workers)
                s.run(workers)
            stage=s.SRC/f'task{n}.py'
            if not stage.is_file() or not (s.SRC/f'task{n}.ready').exists():
                update('awaiting_validated_module',task=n)
                return
            update('local_acceptance_and_analysis',task=n)
            implementation=import_module(f'week10_f0_study.task{n}')
            implementation.run(workers)
            s.verified(n)
        update('task9_verified')

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    option=cli.add_mutually_exclusive_group()
    option.add_argument('--status',action='store_true')
    option.add_argument('--check',action='store_true')
    option.add_argument('--continue-approved',action='store_true')
    cli.add_argument('--workers',type=int,choices=range(1,7),default=6)
    args=cli.parse_args()
    if not (args.check or args.continue_approved):
        snapshot()
        return
    setup()
    if args.check:
        check_only()
        return
    os.umask(0o077)
    WORK.mkdir(exist_ok=True,parents=True)
    with (WORK/'controller.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            print('An existing controller is active. No duplicate launch.')
            return
        try:proceed(args.workers)
        except Exception as exc:
            phase='paused' if type(exc).__name__=='Paused' else 'needs_review'
            update(phase,error=type(exc).__name__,detail=str(exc)[:250])
            if phase!='paused':raise

if __name__=='__main__':main()
