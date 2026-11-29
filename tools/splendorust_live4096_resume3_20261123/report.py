"""Post-exit report and at most two figures; no games, models or new analysis."""
from datetime import datetime
from pathlib import Path
import math,os
from . import common as c,acceptance
from tools.splendorust_collection4096_resume_20261118_v2.ownership import verify_observations


def percent(value):return f'{100*value:.2f}%'
def elo_label(value):
    if value is None:return 'unbounded'
    if value=='negative_infinity':return '-infinity'
    if value=='positive_infinity':return '+infinity'
    return f'{value:+.1f}'


def facts(analysis,accepted,summary,owner_exit,claim):
    """Formatting inputs from accepted immutable receipts only."""
    look=analysis['decision']['look'];played=accepted['parallel_play_seconds']
    c.require(summary['games']==accepted['games']==look['pairs']*2 and
        type(played) in (int,float) and math.isfinite(played) and played>0,'Exact accepted report sample')
    integrity=accepted['final_raw_archive_integrity']
    c.require(accepted['benchmark_label']=='thrice_amended_recovered_benchmark' and
        accepted['disclosed_interrupted_move_retries']==12 and accepted['prior_disclosed_interrupted_move_retries']==8 and
        accepted['newly_disclosed_interrupted_move_retries']==4 and
        accepted['newly_completed_game_endings']==summary['games']-1542 and
        integrity['status']=='passed' and integrity['all_three_stopped_attempts_complete'] is True and
        integrity['all_file_bytes_rehashed'] is True and accepted['qualified_logging_exception'] is not None,
        'Third recovery report requires all12 disclosures and completed full archive integrity')
    elapsed=datetime.fromisoformat(owner_exit['time']).timestamp()-claim['unix_origin']
    c.require(math.isfinite(elapsed) and elapsed>0,'Observed complete owner wall time')
    return dict(games=summary['games'],pairs=look['pairs'],score=look['score'],
        interval=[look['lower'],look['upper']],elo=analysis['elo'],elo_interval=analysis['adjusted_elo_interval'],
        classification=analysis['decision']['classification'],stop_reason=analysis['decision']['stop_reason'],
        per_candidate=analysis['per_candidate'],outcome=analysis['outcome'],
        historical_gates=analysis['pooled_descriptive']['historical_gates'],
        timings=accepted['move_timings_seconds'],timeout_forfeits=accepted['timeout_forfeits'],
        serial_replay_games=accepted['serial_replay_games'],serial_replay_decisions=accepted['serial_replay_decisions'],
        play_seconds=played,recovery_endings=accepted['newly_completed_game_endings'],
        recovery_endings_per_hour=accepted['newly_completed_game_endings']*3600/played,
        benchmark_label='thrice_amended_recovered_benchmark',disclosed_interrupted_move_retries=12,
        prior_disclosed_interrupted_move_retries=8,newly_disclosed_interrupted_move_retries=4,
        qualified_logging_exception=accepted['qualified_logging_exception'],final_raw_archive_integrity=integrity,
        original_attempt_status='incomplete_preserved',
        total_seconds=elapsed,models_executed=0,new_games=0)


def markdown(data,figures):
    interval=' to '.join(percent(x) for x in data['interval'])
    elo_interval=' to '.join(elo_label(x) for x in data['elo_interval'])
    names={'proven_better':'The pooled training recipe is proven better',
        'proven_worse':'The pooled training recipe is proven worse','unresolved':'The result is unresolved'}
    title=names[data['classification']]
    lines=['# Thrice-amended recovered live test of the 4,096-game models against EF8A','',
        'The original attempt remains incomplete after the 21 November Windows Update restart, and its first recovery '
        'remains incomplete after the 22 November user-requested pause. The second recovery was interrupted by the '
        '23 November Windows DPC watchdog crash. The third recovery preserves all 1,542 completed games and '
        '104 accepted moves in the four unfinished games. Four further interrupted decisions '
        'were each authorized for one disclosed retry, in addition to the eight earlier exceptions; the original players, '
        'paired sample, analysis rules and absolute study deadlines were retained. No original interrupted '
        'decision is represented as an on-time completed response.','',
        'One separately approved logging exception concerns the last accepted move in lane 0, game 1542, ply 45 '
        '(request 4703): its duplicate raw output and clock-log lines are absent. The complete durable response packet, '
        'original trusted response clock, input/link, full independent forensic record and reconstructed transition '
        'all agreed. No missing bytes or clean service exit were invented. The complete retained raw archives of '
        'all three interrupted attempts passed final byte-integrity checks.','',
        f"**{title}.** Across {data['games']:,} games ({data['pairs']:,} independent swapped-seat pairs), "
        f"the candidate score was **{percent(data['score'])}**, with a sequentially adjusted interval of **{interval}**. "
        f"The corresponding matchup Elo difference is **{elo_label(data['elo'])}** ({elo_interval}). "
        f"The frozen stopping reason was **{data['stop_reason'].replace('_',' ')}**.",'',
        'Both committed training seeds were tested, each on its own fresh setups, against EF8A. '
        'Every player used 512 simulations, three worlds and the same inference/search route. Draws score one half.',
        '', '| Candidate | Score | Ordinary paired 95% interval | Seat 0 | Seat 1 |',
        '| --- | ---: | --- | ---: | ---: |']
    for model,row in data['per_candidate'].items():
        lines.append(f"| {model} | {percent(row['score'])} | {' to '.join(percent(x) for x in row['ci95'])} | "
            f"{percent(row['seats'][0])} | {percent(row['seats'][1])} |")
    lines.extend(['','The individual-seed intervals and seat results are descriptive. They do not independently authorize '
        'promotion or choosing whichever seed scored higher. The pooled interval accounts for the nine planned looks.',
        '',f"![Scores and uncertainty]({figures[0].name})",'',
        '## What this result establishes',''])
    if data['classification']=='proven_better':
        lines.append('The average result of the two fixed 4,096-game training seeds beats the original model in this '
            'matched 512-simulation matchup. This establishes that the offline training gain carried into playing strength '
            'for this recipe and opponent. It does not establish superhuman play or independently prove either seed superior.')
    elif data['classification']=='proven_worse':
        lines.append('The training recipe performed worse than EF8A in this matched matchup. The offline improvement did '
            'not translate into a stronger player here. EF8A remains the reference.')
    else:
        lines.append('This sample did not establish superiority or inferiority under the frozen rules. This is not proof '
            'of equality: a small gain can remain unresolved. EF8A remains the reference.')
    timing=data['timings']
    lines.extend(['','## Timing and verification','',
        f"Completed original moves: median **{timing['median']:.3f} s**, 95th percentile **{timing['p95']:.3f} s**, "
        f"99th percentile **{timing['p99']:.3f} s**, maximum **{timing['maximum']:.3f} s**. "
        f"{timing['over_one_second']:,}/{timing['count']:,} completed moves exceeded one second. "
        f"There were **{data['timeout_forfeits']} timeout forfeits**; they remain in the score. "
        'These timings pool both candidates and EF8A, exclude serial replays and exclude failed-decision durations.',
        '',f"Recovery playing stages took **{data['play_seconds']/3600:.2f} h** and produced "
        f"**{data['recovery_endings']:,} new game endings** (including the four continued games), "
        f"or **{data['recovery_endings_per_hour']:.1f} endings/h**. "
        'This excludes the previous 1,542 completed games and is not a whole-benchmark throughput or speedup estimate. '
        f"Elapsed time from the original study start, including downtime, recovery preparation, replays and acceptance, "
        f"was **{data['total_seconds']/3600:.2f} h**.",
        '', f"Every saved game passed the independent transition and evidence audit. Mandatory serial reproduction covered "
        f"**{data['serial_replay_games']} games / {data['serial_replay_decisions']:,} accepted decisions**, requiring exact actions, "
        'root visits, value bytes and outcomes. Only the twelve explicitly authorized interrupted moves across all three recoveries were retried; '
        'genuine deadline losses were retained. New-process native ownership, actual owner/launcher exits and cleanup '
        'were verified. Original interrupted services remain recorded as interrupted, with retained startup ownership, '
        'actual absence and, where applicable, the earlier forced-retirement evidence.'])
    if len(figures)>1:lines.extend(['',f'![Completed response times]({figures[1].name})'])
    gates=data['historical_gates']
    lines.extend(['','Historical gates are descriptive only: '
        f"score at least 55%: {gates['score_at_least_55']}; ordinary lower bound above 50%: {gates['ordinary_lower_above_50']}; "
        f"each seat at least 50%: {gates['each_seat_at_least_50']}. They did not alter the stopping decision.",
        '', '## The next step',''])
    if data['outcome']['adoption_consideration_supported']:
        lines.append('The result supports asking the user whether to adopt the pre-designated larger_r0 as the next reference '
            'and teacher: the pooled recipe passed superiority, and larger_r0 scored above 50%. Its individual result is a '
            'pre-declared sanity check, not a separate superiority proof. Nothing has been promoted or launched automatically.')
    elif data['classification']=='proven_better':
        lines.append('Keep EF8A for now and review the seed disagreement: the pooled recipe passed, but the pre-designated '
            'larger_r0 did not satisfy its above 50% sanity condition. Do not switch to the better-looking seed after seeing the result.')
    else:lines.append('Keep EF8A and review the combined training and live evidence before committing to another study. '
        'No automatic promotion, new collection, training or follow-up launch occurs.')
    lines.extend(['','## The broader picture','',
        'The project is testing whether learning from more independent self-play games can improve a fixed-size network, '
        'after stronger search budgets reliably improved the original player. This live comparison connects the previously '
        'observed offline learning gain to actual wins under matched search. A favorable result would support the next learning '
        'cycle; an unresolved or negative result constrains what can be inferred from offline prediction errors.',
        '', 'This remains a two-player benchmark against one reference opponent. It does not establish a human or superhuman '
        'level, robustness against every opponent, or one-second deployment reliability. Corrected card costs and noble '
        'requirements are mandatory; the inherited late-game native heuristic, forced-pass/deadlock conventions and '
        'pre-reveal auxiliary choices remain unchanged. The per-move guards are 119 seconds internal and 120 seconds external.',
        '', 'The original EF8A reference remains unchanged until an explicit user decision.'])
    return '\n'.join(lines)+'\n'


def charts(folder,data):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    folder=Path(folder);paths=[]
    with plt.rc_context({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white'}):
        fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
        labels=['Pooled recipe','larger_r0','larger_r1']
        scores=[data['score']]+[data['per_candidate'][m]['score'] for m in c.CANDIDATES]
        intervals=[data['interval']]+[data['per_candidate'][m]['ci95'] for m in c.CANDIDATES]
        colors=['#1767a5','#008c82','#8256a8']
        for i,(score,interval,color) in enumerate(zip(scores,intervals,colors)):
            ax.errorbar(100*score,2-i,xerr=[[100*(score-interval[0])],[100*(interval[1]-score)]],
                fmt='o',color=color,markersize=9,capsize=6,elinewidth=2)
            ax.annotate(percent(score),(100*score,2-i),xytext=(0,12),textcoords='offset points',ha='center',color=color)
        ax.axvline(50,color='#777777',linestyle='--',linewidth=1.2)
        ax.set_yticks([2,1,0],labels);ax.set_ylim(-.5,2.5)
        ax.set_xlim(max(0,100*min(x[0] for x in intervals)-3),min(100,100*max(x[1] for x in intervals)+3))
        ax.set_xlabel('Score against EF8A (%) — draws count as half')
        ax.set_title(f"4,096-game training: live result over {data['games']:,} games",loc='left',pad=18,weight='bold')
        ax.grid(axis='x',alpha=.15)
        fig.supxlabel('Pooled: sequentially adjusted interval. Each seed: descriptive ordinary 95% interval.',fontsize=9)
        path=folder/'score_intervals.png';tmp=path.with_name(path.name+'.pending')
        fig.savefig(tmp,format='png',dpi=160);plt.close(fig);os.rename(tmp,path);paths.append(path)
        timing=data['timings'];counts=timing['histogram_counts'];edges=timing['histogram_edges_seconds']
        fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
        labels=[f'{a:g}–{b:g}' for a,b in zip(edges,edges[1:])]
        ax.bar(labels,[100*x/timing['count'] for x in counts],color='#1767a5',width=.75)
        ax.set_ylabel('Completed original moves (%)');ax.set_xlabel('Response time (seconds); failed moves excluded')
        ax.set_title('Thinking time at matched 512-simulation search',loc='left',pad=18,weight='bold')
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        fig.supxlabel(f"Median {timing['median']:.2f} s · p95 {timing['p95']:.2f} s · max {timing['maximum']:.2f} s · "
            f"{data['timeout_forfeits']} timeout forfeits retained in score",fontsize=10)
        path=folder/'response_times.png';tmp=path.with_name(path.name+'.pending')
        fig.savefig(tmp,format='png',dpi=160);plt.close(fig);os.rename(tmp,path);paths.append(path)
    return paths


def load_completed():
    plan=c.read(c.PLAN);plan_item=c.artifact(c.PLAN)
    root_exit=c.read(c.OUT/'observed_owner_exit.json');outer_exit=c.read(c.OUT/'observed_launcher_exit.json')
    c.require(root_exit['status']=='passed' and root_exit['actual_root_exit']==0 and root_exit['error'] is None and
        root_exit['cleanup_errors']==[] and root_exit['plan']==plan_item,'Report requires actual successful owner exit')
    verify_observations(root_exit)
    c.require(outer_exit['status']=='passed' and outer_exit['error'] is None and outer_exit['actual_launcher_exit']==0 and
        outer_exit['exact_launcher_absent'] is True and outer_exit['actual_exit_observed'] is True and
        outer_exit['plan']==plan_item and outer_exit['observed_owner_exit']==c.artifact(c.OUT/'observed_owner_exit.json') and
        outer_exit['launcher_identity']==root_exit['launcher_identity'],'Report requires independently observed actual launcher exit')
    for identity in [root_exit['identity'],*root_exit['observed_owned_identities'],outer_exit['launcher_identity']]:
        c.require(not c.exact_alive(identity),'All exact original owner, worker and launcher identities absent')
    complete=acceptance.read_bound(root_exit['completion'])
    c.require(complete['status']=='passed' and complete['identity']==root_exit['identity'] and
        complete['payload']['status']=='verified_pending_actual_root_exit','Exact accepted completed owner result')
    summary_item=complete['payload']['summary'];summary=acceptance.read_bound(summary_item)
    c.require(summary['schema']=='live4096_main_summary_v1' and summary['mode']=='main' and
        summary['plan']==plan_item,'Only completed main benchmark can be reported')
    checked=acceptance.verify_execution(complete['payload']['independent_acceptance'],plan,
        expected_request=dict(mode='acceptance',summary=summary_item),expected_module=c.PACKAGE+'.acceptance')
    accepted=checked['payload'];c.require(accepted['status']=='passed' and accepted['schema']==acceptance.SCHEMA,
        'Exact independent acceptance worker result')
    final=acceptance.read_bound(summary['analyses'][-1])
    c.require(final['analysis']['decision']==accepted['statistical_stop'] and final['analysis']['outcome']==accepted['outcome'] and
        final['analysis']['decision']['stop'] is True,'Final scored look agrees with independent acceptance')
    c.verify(plan['worker_inputs'])
    return plan,summary,accepted,final['analysis'],root_exit,c.read(c.OUT/'claim.json')


def write():
    from tools.future_training_rules_20261021 import verify_runtime_sources
    sources=verify_runtime_sources();plan,summary,accepted,analysis,exit_receipt,claim=load_completed()
    c.require(sources==plan['corrected_source_receipt'],'Post-exit report uses frozen corrected sources')
    def boundary():
        c.check_deadlines(dict(monotonic_origin=claim['monotonic_origin'],unix_origin=claim['unix_origin'],
            monotonic_deadline=claim['monotonic_origin']+plan['limits']['total_seconds'],
            unix_deadline=claim['unix_origin']+plan['limits']['total_seconds']))
    boundary()
    data=facts(analysis,accepted,summary,exit_receipt,claim)
    folder=c.OUT/'report';folder.mkdir(parents=True,exist_ok=False)
    figures=charts(folder,data)
    boundary()
    path=folder/'report.md';temporary=folder/'report.md.pending'
    with temporary.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(markdown(data,figures));stream.flush();os.fsync(stream.fileno())
    os.rename(temporary,path)
    boundary()
    return c.save(folder/'report.json',dict(status='passed',report=c.artifact(path),figures=[c.artifact(p) for p in figures],
        facts=data,summary=c.artifact(c.OUT/'main_summary.json'),final_analysis=summary['analyses'][-1],
        actual_owner_exit=c.artifact(c.OUT/'observed_owner_exit.json'),actual_launcher_exit=c.artifact(c.OUT/'observed_launcher_exit.json'),
        model_calls=0,new_games=0,automatic_promotion=False,corrected_source_receipt=sources))
