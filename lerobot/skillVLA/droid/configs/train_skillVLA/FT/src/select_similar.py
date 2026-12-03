"""Choose a coherent episode subset from a saved SBD gallery; no model inference."""
from __future__ import annotations

import argparse
from hashlib import sha256
from html.parser import HTMLParser
import itertools
import json
from pathlib import Path
import re


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        nxt = [i]
        for j, y in enumerate(b, 1):
            nxt.append(min(nxt[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = nxt
    return row[-1] / max(len(a), len(b), 1)


def distances(a, b):
    """Exact code edit + normalized boundary/count mismatch + relative duration."""
    code = edit_distance([x[2] for x in a], [x[2] for x in b])
    aa = [s[0] / a[-1][1] for s in a[1:]]
    bb = [s[0] / b[-1][1] for s in b[1:]]
    if aa and bb:
        nearest = (sum(min(abs(x-y) for y in bb) for x in aa) / len(aa)
                   + sum(min(abs(y-x) for x in aa) for y in bb) / len(bb)) / 2
        boundary = .5 * abs(len(a)-len(b)) / max(len(a), len(b)) + .5 * min(1., 2*nearest)
    else:
        boundary = float(aa != bb)
    duration = abs(a[-1][1]-b[-1][1]) / max(a[-1][1], b[-1][1])
    return dict(code=code, boundary=boundary, duration=duration,
                total=.6*code + .3*boundary + .1*duration)


def select(records, count):
    records = sorted(records, key=lambda r: r['episode_id'])
    n = len(records)
    if not 2 <= count <= n:
        raise ValueError(f'count must be between 2 and {n}')
    skills = [r['variants'][0]['skills'] for r in records]
    matrix = [[0.] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            matrix[i][j] = matrix[j][i] = distances(skills[i], skills[j])['total']
    best = None
    for center in range(n):
        group = sorted(sorted(range(n), key=lambda j: (matrix[center][j], j))[:count])
        objective = sum(matrix[i][j] for i, j in itertools.combinations(group, 2))
        while True:
            moves = ((objective - sum(matrix[i][j] for j in group)
                      + sum(matrix[out][j] for j in group if j != i), i, out)
                     for i in group for out in range(n) if out not in group)
            candidate = min(moves, default=None)
            if candidate is None or candidate[0] >= objective - 1e-12:
                break
            objective, inside, outside = candidate
            group = sorted([i for i in group if i != inside] + [outside])
        if best is None or (round(objective, 12), group) < (round(best[0], 12), best[1]):
            best = objective, group
    objective, group = best
    center = min(group, key=lambda i: (sum(matrix[i][j] for j in group), i))
    group.sort(key=lambda i: (matrix[center][i], i))
    baseline = sum(matrix[i][j] for i, j in itertools.combinations(range(n), 2)) / (n*(n-1)/2)
    return dict(episode_ids=[records[i]['episode_id'] for i in group],
                center_episode=records[center]['episode_id'],
                mean_pair_distance=objective/(count*(count-1)/2),
                all_episodes_mean_pair_distance=baseline,
                members=[dict(episode_id=records[i]['episode_id'],
                              distances_to_center=distances(skills[center], skills[i]),
                              skills=skills[i]) for i in group])


class Cards(HTMLParser):
    """Locate saved gallery cards without rewriting their player/video paths."""
    def __init__(self, source):
        super().__init__()
        self.source = source
        self.offsets = [0]
        for match in re.finditer('\n', source):
            self.offsets.append(match.end())
        self.stack, self.cards = [], {}
        self.grid = None
        self.feed(source)

    def position_index(self):
        line, column = self.getpos()
        return self.offsets[line-1] + column

    def handle_starttag(self, tag, attrs):
        if tag == 'div':
            start = self.position_index()
            self.stack.append((start, start+len(self.get_starttag_text()), dict(attrs)))

    def handle_endtag(self, tag):
        if tag != 'div':
            return
        start, inner, attrs = self.stack.pop()
        classes = attrs.get('class', '').split()
        if 'grid' in classes:
            self.grid = inner, self.position_index()
        if 'card' in classes:
            card = self.source[start:self.position_index()+len('</div>')]
            episode = int(re.search(r'local episode (\d+)', card)[1])
            if episode in self.cards:
                raise ValueError(f'Duplicate episode card {episode}')
            self.cards[episode] = card


def overview(result, fps, colors):
    rows = []
    for rank, member in enumerate(result['members'], 1):
        ep, skills = member['episode_id'], member['skills']
        total = skills[-1][1]
        bars = ''.join(
            f'<span style="flex:{end-start};background:{colors[code]}" '
            f'title="FSQ {code} · {start/fps:.2f}–{end/fps:.2f}s">{code}</span>'
            for start, end, code in skills)
        sequence = ' → '.join(str(s[2]) for s in skills)
        label = ' · 중심' if ep == result['center_episode'] else ''
        rows.append(f'<tr><td>{rank}</td><td><a href="#episode-{ep}">Episode {ep}{label}</a></td>'
                    f'<td>{total/fps:.1f}초 · {len(skills)} skills</td>'
                    f'<td><div class="similar-bar">{bars}</div><div class="similar-sequence">{sequence}</div></td>'
                    f'<td>{member["distances_to_center"]["total"]:.3f}</td></tr>')
    ids = ', '.join(map(str, sorted(result['episode_ids'])))
    return (f'<section class="similar-overview"><h2>비슷한 {len(rows)}개 · 분할과 코드 순서</h2>'
            f'<p>Episode ID: <strong>{ids}</strong> (0부터 시작) · 중심: Episode {result["center_episode"]}</p>'
            '<p>막대 폭은 각 에피소드의 전체 길이를 100%로 맞췄어요. 색과 숫자는 FSQ 코드, 경계선은 스킬 전환입니다.</p>'
            '<div class="similar-table"><table><thead><tr><th>가까운 순서</th><th>영상으로 이동</th>'
            '<th>길이 · 스킬 수</th><th>분할 막대 · 코드 순서 (시작 → 끝)</th><th>중심과 거리 ↓</th>'
            '</tr></thead><tbody>' + ''.join(rows) + '</tbody></table></div>'
            '<details><summary>어떻게 골랐나요?</summary><p>같은 FSQ 코드의 순서 차이 60%, 분할 위치·스킬 개수 차이 30%, '
            '전체 길이 차이 10%를 합쳤어요. 코드 번호의 숫자 크기는 거리로 쓰지 않고, 같은 코드인지 비교합니다. '
            '연속해서 같은 코드로 나뉜 스킬도 합치지 않았어요.</p>'
            '<p>모든 에피소드를 시작 후보로 삼아 가까운 그룹을 만들고, 한 개씩 교체하며 그룹 내 평균 거리를 줄였습니다. '
            '전역 최적해나 동작 의미의 동일성을 보장하는 분류는 아니며, 영상으로 확인할 후보입니다.</p>'
            f'<p>그룹 평균 거리 {result["mean_pair_distance"]:.3f} · 전체 {result["source_episode_count"]}개 평균 거리 '
            f'{result["all_episodes_mean_pair_distance"]:.3f}. 낮을수록 이 기준에서 비슷합니다. 성공률이 아닙니다.</p>'
            '<p><a href="src/similar_' + str(len(rows)) + '.json">선택 ID · 기준 · 거리 JSON</a></p>'
            '</details></section>')


STYLE = '''<style>
.similar-overview{text-align:left;background:#192231;border:1px solid #344153;border-radius:12px;padding:22px}
.similar-overview p{color:#c8d6e8;line-height:1.7}.similar-overview a{color:#93c5fd}
.similar-table{overflow:auto}table{border-collapse:collapse;width:100%;min-width:850px}
th,td{text-align:left;padding:12px 9px;border-bottom:1px solid #344153}th{color:#a9bdd6;font-size:13px}
td:nth-child(2),td:nth-child(3){white-space:nowrap}td:nth-child(4){width:55%}
.similar-bar{display:flex;height:32px;min-width:320px;border-radius:4px;overflow:hidden}
.similar-bar span{display:flex;justify-content:center;align-items:center;min-width:0;border-right:1px solid #fff8;color:white;text-shadow:0 1px 3px #000;font-weight:700;font-size:12px}
.similar-sequence{color:#b8c8dd;font-size:12px;margin-top:6px}details{margin-top:18px;color:#b8c8dd}
.card{scroll-margin-top:12px}.card>.similar-heading{font-size:20px;margin:5px 0 12px;color:#e6edf5}
</style>'''


def run(report, count):
    report = report.resolve()
    source = (report/'index.html').read_text()
    saved = json.loads((report/'src/selection.json').read_text())
    records = saved['results']
    if len({r['task_id'] for r in records}) != 1:
        raise ValueError('Select one task gallery; do not group different tasks together')
    result = select(records, count)
    parsed = Cards(source)
    if parsed.grid is None or len(parsed.cards) != len(records):
        raise ValueError('HTML cards and saved selection do not match')
    first = parsed.cards[result['center_episode']]
    fps = float(re.search(r"data-fps=['\"]([^'\"]+)", first)[1])
    colors = {}
    for card in parsed.cards.values():
        for match in re.finditer(r'background:(#[0-9a-fA-F]{6})[^>]*>\s*(\d+)</button>', card):
            colors[int(match[2])] = match[1]
    result.update(source_report=str(report/'index.html'),
                  source_selection_sha256=sha256((report/'src/selection.json').read_bytes()).hexdigest(),
                  count=count, source_episode_count=len(records), fps=fps,
                  method='deterministic_all_seed_nearest_then_single_swap_pairwise_descent',
                  weights=dict(code_edit=.6, normalized_boundaries_and_count=.3, duration=.1),
                  episode_id_base=0, training_selection_modified=False)
    cards = []
    for member in result['members']:
        ep = member['episode_id']
        card = parsed.cards[ep]
        card = card.replace("<div class='card'>", f"<div class='card' id='episode-{ep}'>"
                            f"<h2 class='similar-heading'>Episode {ep} · <a href='#overview'>비교표 ↑</a></h2>", 1)
        cards.append(card)
    begin, end = parsed.grid
    result_page = source[:begin] + '<div id="overview"></div>' + overview(result, fps, colors) + ''.join(cards) + source[end:]
    result_page = re.sub(r'<h1>.*?</h1>', f'<h1>DROID coffee · 비슷한 {count}개 에피소드</h1>', result_page, count=1)
    result_page = result_page.replace('</head>', STYLE+'</head>', 1)
    result_page = result_page.replace('</h1>', '</h1><p><a href="index.html">전체 50개 SBD로 돌아가기</a></p>', 1)
    # Preserve all relative media URLs by keeping the report beside index.html.
    output = report/f'similar_{count}.html'
    output.write_text(result_page)
    (report/f'src/similar_{count}.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    link = f'<p class="similar-subset-link"><a href="similar_{count}.html">분할·코드 순서가 비슷한 {count}개 모아보기</a></p>'
    if link not in source:
        (report/'index.html').write_text(source.replace('</h1>', '</h1>'+link, 1))
    print(json.dumps(dict(output=str(output), **{k: result[k] for k in ('episode_ids', 'center_episode', 'mean_pair_distance')}), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True, help='Existing SBD gallery directory')
    parser.add_argument('--count', type=int, default=10)
    args = parser.parse_args()
    run(args.report, args.count)
