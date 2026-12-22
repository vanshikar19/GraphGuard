"""Temporal motifs in the first million IBM HI-Small rows. Labels never select cases."""
import csv, json
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path

def scan(path, out):
    times = {}
    origin = datetime(2022,9,1)
    ids = {}
    events = []
    with path.open(encoding='utf-8-sig') as f:
        reader = csv.reader(f)
        next(reader)
        for count,r in enumerate(islice(reader,1000000),1):
            a,b = [ids.setdefault(key,len(ids)) for key in (tuple(r[1:3]),tuple(r[3:5]))]
            if a==b:
                continue
            if r[0] not in times:
                times[r[0]] = int((datetime.strptime(r[0],'%Y/%m/%d %H:%M')-origin).total_seconds()/60)
            events.append((times[r[0]],a,b,float(r[7]),r[8],float(r[5]),r[6],int(r[10])))
    assert count==1000000
    events.sort(key=lambda e:e[0])
    incoming,outgoing = defaultdict(list),defaultdict(list)
    for e in events:
        incoming[e[2]].append(e)
        outgoing[e[1]].append(e)
    def export(sequence):
        aliases = {}
        rows = []
        for minute,a,b,amt,cur,_,_,tag in sequence:
            src,dst = [aliases.setdefault(i,chr(65+len(aliases))) for i in (a,b)]
            rows.append([(origin+timedelta(minutes=minute)).strftime('%Y-%m-%d %H:%M'),src,dst,amt,cur,tag])
        return rows
    def fans(groups, other):
        for entries in groups.values():
            if len(entries)<5:
                continue
            for i,first in enumerate(entries):
                seen = {}
                for j in range(i,len(entries)):
                    e = entries[j]
                    if e[0]-first[0]>60:
                        break
                    seen.setdefault(e[other],e)
                    if len(seen)==5:
                        yield list(seen.values())
                        break
                if len(seen)==5:
                    break
    def paths(cycle):
        found=set()
        for e in events:
            t,a,b = e[:3]
            for f in outgoing.get(b,()):
                if f[0]<=t or f[2]==a:
                    continue
                if f[0]-t>(4320 if cycle else 1440):
                    break
                if not cycle and not (e[6]==f[4] and 0<.9*e[5]<=f[3]<=e[5]):
                    continue
                for g in outgoing.get(f[2],()):
                    if g[0]<=f[0]:
                        continue
                    if g[0]-t>(4320 if cycle else 1440):
                        break
                    if cycle:
                        if g[2]!=a:
                            continue
                    elif g[2] in (a,b) or not (f[6]==g[4]==e[6]==g[6]==e[4] and 0<.9*f[5]<=g[3]<=f[5]):
                        continue
                    key = tuple(sorted({a,b,f[2],g[2]}))
                    if key not in found:
                        found.add(key)
                        yield [e,f,g]
    report = []
    for name,rule,seq in [
        ('Closed loop','Three accounts form a directed cycle within 72 hours.',paths(True)),
        ('Fan-in','Five distinct senders pay one account within 60 minutes.',fans(incoming,1)),
        ('Fan-out','One account pays five distinct recipients within 60 minutes.',fans(outgoing,2)),
        ('Pass-through','Four accounts in 24 hours. Each intermediary forwards 90–100% of the preceding receipt in one currency.',paths(False))]:
        examples = []
        total = 0
        for group in seq:
            total+=1
            if total<=5:
                examples.append(export(group))
        print(name,total,flush=True)
        report.append(dict(name=name,rule=rule,total=total,examples=examples))
    (out/'patterns.json').write_text(json.dumps(report))

if __name__=='__main__':
    scan(Path('HI-Small_Trans.csv'),Path('results'))

