/* 블로그 관리 화면. GitHub API로 이 저장소에 직접 커밋하며, 한 번의 작업은 커밋 하나로 묶는다. */
(function () {
  'use strict';
  var root = document.getElementById('admin');
  var REPO = root.dataset.repo, BRANCH = root.dataset.branch, KEY = 'blog-admin-token';
  var BOARDS = '_data/boards.json', MAX_IMAGE = 5 * 1024 * 1024;
  /* 비밀번호는 화면을 여는 용도다. 저장 권한은 GitHub 토큰이 지키므로 토큰을 이 저장소에 넣지 않는다. */
  var PIN_SALT = '6962eed1498ef825ab68f1d80f5e1361';
  var PIN_HASH = '6ea4fccc0c2af23533d091b42c22c0fe6a7e435d5401eb0f0fdcd552d25403a0';
  var $ = function (id) { return document.getElementById(id); };
  var token = '', head = '', boards = [], posts = [], blobs = {}, editing = null, images = [], busy = false, dirty = false, keep = false, answer = null, pin = '', original = null;

  /* ---------- 공통 ---------- */
  function say(text, error) { $('status').textContent = text || ''; $('status').classList.toggle('error', !!error); }
  function store(where, value) {
    try { if (value) window[where].setItem(KEY, value); else window[where].removeItem(KEY); } catch (e) { /* 저장소를 못 쓰면 이 화면에서만 유지 */ }
  }
  function saved(where) { try { return window[where].getItem(KEY) || ''; } catch (e) { return ''; } }
  function el(tag, props, children) {
    var node = Object.assign(document.createElement(tag), props || {});
    (children || []).forEach(function (c) { node.append(c); });
    return node;
  }
  function toBase64(bytes) {
    var out = '';
    for (var i = 0; i < bytes.length; i += 32768) out += String.fromCharCode.apply(null, bytes.subarray(i, i + 32768));
    return btoa(out);
  }
  function fromBase64(text) {
    return new TextDecoder().decode(Uint8Array.from(atob(text.replace(/\s/g, '')), function (c) { return c.charCodeAt(0); }));
  }

  /* ---------- 비밀번호 ---------- */
  function unhex(text) { return Uint8Array.from(text.match(/../g), function (h) { return parseInt(h, 16); }); }
  function base() { return crypto.subtle.importKey('raw', new TextEncoder().encode(pin), 'PBKDF2', false, ['deriveBits', 'deriveKey']); }
  function rule(salt) { return { name: 'PBKDF2', hash: 'SHA-256', iterations: 600000, salt: salt }; }
  async function checkPin() {
    var bits = new Uint8Array(await crypto.subtle.deriveBits(rule(unhex(PIN_SALT)), await base(), 256));
    return Array.from(bits, function (b) { return b.toString(16).padStart(2, '0'); }).join('') === PIN_HASH;
  }
  async function tokenKey(salt) { return crypto.subtle.deriveKey(rule(salt), await base(), { name: 'AES-GCM', length: 256 }, false, ['encrypt', 'decrypt']); }
  async function seal(text) {
    var salt = crypto.getRandomValues(new Uint8Array(16)), iv = crypto.getRandomValues(new Uint8Array(12));
    var data = await crypto.subtle.encrypt({ name: 'AES-GCM', iv: iv }, await tokenKey(salt), new TextEncoder().encode(text));
    return [salt, iv, new Uint8Array(data)].map(toBase64).join('.');
  }
  async function unseal(text) {
    try {
      var p = text.split('.').map(function (x) { return Uint8Array.from(atob(x), function (c) { return c.charCodeAt(0); }); });
      return new TextDecoder().decode(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: p[1] }, await tokenKey(p[0]), p[2]));
    } catch (e) { return ''; }
  }

  async function api(path, options) {
    options = options || {};
    var res;
    try {
      res = await fetch('https://api.github.com' + path, {
        method: options.method || 'GET', cache: 'no-store',
        headers: { Authorization: 'Bearer ' + token, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28' },
        body: options.body ? JSON.stringify(options.body) : undefined
      });
    } catch (e) { throw new Error('GitHub에 연결하지 못했습니다. 인터넷 연결을 확인해 주세요.'); }
    if (!res.ok) {
      var error = new Error(
        res.status === 401 ? '토큰이 올바르지 않거나 만료되었습니다. 다시 로그인해 주세요.' :
        res.status === 403 || res.status === 404 ? '토큰에 이 저장소의 Contents 쓰기 권한이 있는지 확인해 주세요.' :
        'GitHub 요청에 실패했습니다. (' + res.status + ')');
      error.status = res.status;
      throw error;
    }
    return options.text ? res.text() : res.json();
  }
  function git(path, options) { return api('/repos/' + REPO + '/git/' + path, options); }

  /* ---------- 글 형식 ---------- */
  function unquote(v) {
    v = v.trim();
    if (v[0] === '"') { try { return JSON.parse(v); } catch (e) { return v.slice(1, -1); } }
    return v[0] === "'" ? v.slice(1, -1).replace(/''/g, "'") : v;
  }
  function parse(path, text) {
    var m = text.replace(/^\uFEFF/, '').match(/^---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)([\s\S]*)$/);
    var front = m ? m[1] : '', body = m ? m[2] : text;
    var get = function (key) { var f = front.match(new RegExp('^' + key + ':[ \\t]*(.*)$', 'm')); return f ? f[1].trim() : ''; };
    var raw = get('categories') || get('category');
    var list = raw.replace(/^\[|\]$/g, '').split(raw[0] === '[' ? ',' : /\s+/).map(unquote).filter(Boolean);
    return { path: path, front: front, body: body, title: unquote(get('title')) || path, categories: list,
      date: get('date') || (path.match(/\d{4}-\d{2}-\d{2}/) || [''])[0] };
  }
  /* 화면에서 고친 값만 바꾸고, 알지 못하는 머리말 항목은 그대로 둔다. */
  function serialize(post, values) {
    var front = post ? post.front : 'layout: post';
    var set = function (key, value) {
      var line = key + ': ' + value, at = new RegExp('^' + key + ':.*$', 'm');
      front = at.test(front) ? front.replace(at, function () { return line; }) : front + '\n' + line;
    };
    if (!post || post.title !== values.title) set('title', JSON.stringify(values.title));
    if (!post || localDate(post.date) !== values.date) set('date', values.date.replace('T', ' ') + ':00 +0900');
    if (!post || post.categories.join() !== values.categories.join()) {
      front = front.replace(/^category:.*(\r?\n|$)/m, '').replace(/\s+$/, '');
      set('categories', '[' + values.categories.join(', ') + ']');
    }
    /* 본문을 고치지 않았다면 줄바꿈까지 원본 그대로 둔다. */
    if (post && values.body === shown(post)) return '---\n' + front + '\n---\n' + post.body;
    var body = values.body, liquid = /\{\{|\{%/;
    /* 본문에 처음 들어온 {{ }}는 사이트 빌드를 멈추게 할 수 있어 문자 그대로 표시한다. */
    if (liquid.test(body) && !(post && liquid.test(post.body))) body = '{% raw %}\n' + body.replace(/\{%-?\s*(end)?raw\s*-?%\}/g, '') + '\n{% endraw %}';
    return '---\n' + front + '\n---\n' + (post ? '' : '\n') + body.replace(/\s*$/, '\n');
  }
  function shown(post) { return post.body.replace(/\r\n?/g, '\n').replace(/^\n/, ''); }
  function kst(date) { return new Date(date.getTime() + 9 * 36e5).toISOString().slice(0, 16); }
  function localDate(text) {
    var m = text.match(/^(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2})(?::\d{2})?)?\s*(Z|[+-]\d{2}:?\d{2})?/);
    if (!m) return '';
    var zone = (m[3] || '+09:00').replace(/^([+-]\d{2})(\d{2})$/, '$1:$2');
    return kst(new Date(m[1] + 'T' + (m[2] || '00:00') + ':00' + zone));
  }

  /* ---------- 불러오기와 저장 ---------- */
  async function load() {
    head = (await git('ref/heads/' + BRANCH)).object.sha;
    var tree = await git('trees/' + head + '?recursive=1');
    if (tree.truncated) throw new Error('저장소가 너무 커서 목록을 모두 읽지 못했습니다.');
    var files = tree.tree.filter(function (f) { return f.type === 'blob' && (f.path === BOARDS || /^_posts\/.+\.(md|markdown)$/i.test(f.path)); });
    await Promise.all(files.map(async function (f) {
      if (blobs[f.sha] === undefined) blobs[f.sha] = fromBase64((await git('blobs/' + f.sha)).content);
    }));
    var config = files.find(function (f) { return f.path === BOARDS; });
    if (!config) throw new Error('게시판 설정 파일(' + BOARDS + ')이 저장소에 없습니다.');
    boards = JSON.parse(blobs[config.sha]);
    original = null;
    posts = files.filter(function (f) { return f !== config; }).map(function (f) { return parse(f.path, blobs[f.sha]); })
      .sort(function (a, b) { return localDate(b.date).localeCompare(localDate(a.date)); });
  }
  /* changes: [{path, text} | {path, base64} | {path, remove:true}] */
  async function commit(message, changes) {
    var tree = await Promise.all(changes.map(async function (c) {
      var item = { path: c.path, mode: '100644', type: 'blob' };
      if (c.remove) item.sha = null;
      else if (c.base64) item.sha = (await git('blobs', { method: 'POST', body: { content: c.base64, encoding: 'base64' } })).sha;
      else item.content = c.text;
      return item;
    }));
    var base = (await git('commits/' + head)).tree.sha;
    var next = await git('trees', { method: 'POST', body: { base_tree: base, tree: tree } });
    var made = await git('commits', { method: 'POST', body: { message: message, tree: next.sha, parents: [head] } });
    try {
      await git('refs/heads/' + BRANCH, { method: 'PATCH', body: { sha: made.sha, force: false } });
    } catch (e) {
      if (e.status === 409 || e.status === 422) throw new Error('다른 곳에서 먼저 바뀐 내용이 있어 저장하지 않았습니다. 본문을 복사해 두고 새로고침한 뒤 다시 시도해 주세요.');
      throw e;
    }
    head = made.sha;
  }
  async function run(work, doing, done) {
    if (busy) return false;
    busy = true; say(doing);
    root.querySelectorAll('button').forEach(function (b) { b.disabled = true; });
    try { await work(); say(done); return true; }
    catch (e) { say(e.message, true); if (e.status === 401) logout(true); return false; }
    finally { busy = false; root.querySelectorAll('button').forEach(function (b) { b.disabled = false; }); }
  }
  var LIVE = ' 사이트에는 1~2분 뒤에 반영됩니다.';

  /* ---------- 화면 ---------- */
  function board(slug) { return boards.find(function (b) { return b.slug === slug; }); }
  function chain(slug) { var b = board(slug); return b && b.parent ? [b.parent, slug] : [slug]; }
  function label(b) { return b.parent && board(b.parent) ? board(b.parent).name + ' / ' + b.name : b.name; }
  function ordered() {
    var out = [];
    boards.filter(function (b) { return !b.parent; }).forEach(function (b) {
      out.push(b); boards.forEach(function (c) { if (c.parent === b.slug) out.push(c); });
    });
    return out;
  }
  function options(select, first, list) {
    select.replaceChildren();
    first.concat(list.map(function (b) { return [b.slug, label(b)]; })).forEach(function (o) { select.append(new Option(o[1], o[0])); });
  }
  function boardOf(post) {
    var own = post.categories.filter(board);
    return own.find(function (s) { return board(s).parent; }) || own[0] || '';
  }
  function inBoards(slugs) { return posts.filter(function (p) { return p.categories.some(function (c) { return slugs.indexOf(c) >= 0; }); }); }

  function showPosts() {
    var selected = $('filter').value;
    options($('filter'), [['', '전체']], ordered());
    $('filter').value = board(selected) ? selected : '';
    var list = $('filter').value ? inBoards([$('filter').value]) : posts;
    $('posts').replaceChildren.apply($('posts'), list.map(function (p) {
      var b = board(boardOf(p));
      return el('li', {}, [
        el('span', { className: 'grow' }, [p.title, el('small', { textContent: localDate(p.date).slice(0, 10) + ' · ' + (b ? label(b) : '게시판 없음') })]),
        el('a', { href: '#edit=' + encodeURIComponent(p.path), textContent: '수정' }),
        el('button', { type: 'button', className: 'danger', textContent: '삭제', onclick: function () { removePost(p); } })
      ]);
    }));
    if (!list.length) $('posts').append(el('li', { textContent: '아직 글이 없습니다.' }));
  }
  function showEdit(post, slug) {
    editing = post; images = []; dirty = false;
    options($('f-board'), [['', '게시판 선택']], ordered());
    $('edit-title').textContent = post ? '글 수정' : '새 글';
    $('f-title').value = post ? post.title : '';
    $('f-board').value = post ? boardOf(post) : board(slug) ? slug : '';
    $('f-date').value = post ? localDate(post.date) : kst(new Date());
    $('f-body').value = post ? shown(post) : '';
    $('f-image').value = ''; $('preview').hidden = true; $('edit-delete').hidden = !post;
  }
  function showBoards() {
    options($('b-parent'), [['', '없음']], boards.filter(function (b) { return !b.parent; }));
    $('boards').replaceChildren.apply($('boards'), ordered().map(function (b) {
      return el('li', { className: b.parent ? 'child' : '' }, [
        el('span', { className: 'order' }, [arrow(b, -1), arrow(b, 1)]),
        el('span', { className: 'grow' }, [b.name, el('small', { textContent: '글 ' + inBoards([b.slug]).length + '개 · ' + b.slug })]),
        el('a', { href: '#new=' + b.slug, textContent: '글쓰기' }),
        el('button', { type: 'button', textContent: '이름 변경', onclick: function () { openRename(b); } }),
        el('button', { type: 'button', className: 'danger', textContent: '삭제', onclick: function () { removeBoard(b); } })
      ]);
    }));
    $('order-actions').hidden = !original;
  }
  /* 순서는 화면에서 먼저 바꾸고 '순서 저장'을 누를 때 한 번에 커밋한다. original은 저장된 순서다. */
  function neighbor(b, step) {
    var same = boards.filter(function (x) { return (x.parent || '') === (b.parent || ''); });
    return same[same.indexOf(b) + step];
  }
  function arrow(b, step) {
    return el('button', { type: 'button', textContent: step < 0 ? '↑' : '↓', ariaLabel: b.name + (step < 0 ? ' 위로' : ' 아래로'),
      id: 'move-' + b.slug + (step < 0 ? '-up' : '-down'), disabled: !neighbor(b, step), onclick: function () { move(b, step); } });
  }
  function move(b, step) {
    var other = neighbor(b, step);
    if (!other) return;
    if (!original) original = boards;
    boards = boards.map(function (x) { return x === b ? other : x === other ? b : x; });
    if (boards.every(function (x, i) { return x === original[i]; })) { boards = original; original = null; }
    dirty = !!original;
    say(''); showBoards();
    var id = 'move-' + b.slug, first = $(id + (step < 0 ? '-up' : '-down'));
    (first.disabled ? $(id + (step < 0 ? '-down' : '-up')) : first).focus();
  }
  function route() {
    if ($('app').hidden) return;
    if (original) { boards = original; original = null; }
    var parts = location.hash.slice(1).split('='), name = parts[0] || 'posts', value = '';
    try { value = decodeURIComponent((parts[1] || '').replace(/\+/g, ' ')).normalize('NFC'); } catch (e) { /* 잘못된 주소는 목록으로 */ }
    var post = posts.find(function (p) { return p.path.normalize('NFC') === value; });
    if ((name === 'edit' || name === 'delete') && !post) { say('글을 찾지 못했습니다. 이미 삭제되었을 수 있습니다.', true); name = 'posts'; }
    var view = name === 'new' || name === 'edit' ? 'edit' : name === 'boards' ? 'boards' : 'posts';
    ['posts', 'edit', 'boards'].forEach(function (v) { $('view-' + v).hidden = v !== view; });
    document.querySelectorAll('.admin-nav a').forEach(function (a) {
      if (a.hash === '#' + (name === 'delete' ? 'posts' : name)) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
    });
    if (view === 'edit') showEdit(name === 'edit' ? post : null, value); else { dirty = false; (view === 'boards' ? showBoards : showPosts)(); }
    if (name === 'delete' && post) { history.replaceState(null, '', '#posts'); removePost(post); }
  }
  /* 작업 뒤 이동할 때는 결과 안내를 지우지 않는다. */
  function go(hash) { dirty = false; if (location.hash === hash) route(); else { keep = true; location.hash = hash; } }

  function ask(title, text, choices) {
    $('c-title').textContent = title; $('c-text').textContent = text;
    $('c-choice').hidden = !choices;
    $('c-posts').replaceChildren();
    (choices || []).forEach(function (c) { $('c-posts').append(new Option(c[1], c[0])); });
    settle(false);
    if (!$('confirm').open) $('confirm').showModal();
    return new Promise(function (resolve) { answer = resolve; });
  }
  function settle(value) { var done = answer; answer = null; if (done) done(value); }
  $('confirm').addEventListener('submit', function (e) { settle(!!e.submitter && e.submitter.value === 'ok'); });
  /* 닫힘 이벤트는 늦게 올 수 있어, 새 확인 창이 이미 열려 있으면 무시한다. */
  $('confirm').addEventListener('close', function () { if (!$('confirm').open) settle(false); });

  /* ---------- 작업 ---------- */
  async function removePost(post) {
    if (!await ask('글을 삭제할까요?', '"' + post.title + '" 글이 사이트에서 사라집니다. 올린 이미지는 저장소에 남습니다.')) return;
    if (await run(async function () {
      await commit('글 삭제: ' + post.title, [{ path: post.path, remove: true }]); await load();
    }, '글을 삭제하고 있습니다.', '글을 삭제했습니다.' + LIVE)) go('#posts');
  }
  async function removeBoard(target) {
    var gone = boards.filter(function (b) { return b === target || b.parent === target.slug; });
    var slugs = gone.map(function (b) { return b.slug; }), inside = inBoards(slugs), children = gone.length - 1;
    var others = ordered().filter(function (b) { return gone.indexOf(b) < 0; });
    var text = (children ? '하위 게시판 ' + children + '개도 함께 삭제됩니다. ' : '') +
      (inside.length ? '글 ' + inside.length + '개를 어떻게 할지 골라 주세요.' : '게시판에 글이 없습니다.');
    var choices = inside.length ? [['archive', '사이트에서 내리고 저장소에 보관']]
      .concat(others.map(function (b) { return ['move:' + b.slug, label(b) + ' 게시판으로 옮기기']; }), [['delete', '모두 삭제']]) : null;
    if (!await ask('"' + target.name + '" 게시판을 삭제할까요?', text, choices)) return;
    var choice = $('c-posts').value;
    if (await run(async function () {
      var changes = [{ path: BOARDS, text: write(boards.filter(function (b) { return gone.indexOf(b) < 0; })) }];
      inside.forEach(function (p) {
        if (choice.indexOf('move:') === 0) {
          changes.push({ path: p.path, text: serialize(p, { title: p.title, date: localDate(p.date), body: shown(p), categories: chain(choice.slice(5)) }) });
          return;
        }
        if (choice === 'archive') changes.push({ path: p.path.replace(/^_posts\//, '_archive/'), text: '---\n' + p.front + '\n---\n' + p.body });
        changes.push({ path: p.path, remove: true });
      });
      await commit('게시판 삭제: ' + target.name, changes); await load();
    }, '게시판을 삭제하고 있습니다.', '게시판을 삭제했습니다.' + LIVE)) go('#boards');
  }
  function write(list) { return '[\n' + list.map(function (b) { return '  ' + JSON.stringify(b); }).join(',\n') + '\n]\n'; }

  $('order-save').addEventListener('click', async function () {
    if (await run(async function () {
      await commit('게시판 순서 변경', [{ path: BOARDS, text: write(boards) }]); await load();
    }, '순서를 저장하고 있습니다.', '순서를 저장했습니다.' + LIVE)) go('#boards');
  });
  $('order-reset').addEventListener('click', function () { go('#boards'); });

  var renaming = null;
  function openRename(target) {
    renaming = target;
    $('r-name').value = target.name;
    $('rename').showModal();
    $('r-name').select();
  }
  $('r-cancel').addEventListener('click', function () { $('rename').close(); });
  $('rename-form').addEventListener('submit', async function (e) {
    e.preventDefault();
    var target = renaming, name = $('r-name').value.trim();
    $('rename').close();
    if (!name) return say('게시판 이름을 입력해 주세요.', true);
    if (name === target.name) return;
    if (boards.some(function (b) { return b !== target && b.name === name; })) return say('같은 이름의 게시판이 있습니다. 다른 이름을 입력해 주세요.', true);
    if (await run(async function () {
      var next = boards.map(function (b) { return b === target ? Object.assign({}, b, { name: name }) : b; });
      await commit('게시판 이름 변경: ' + target.name + ' → ' + name, [{ path: BOARDS, text: write(next) }]); await load();
    }, '게시판 이름을 바꾸고 있습니다.', '게시판 이름을 바꿨습니다.' + LIVE)) go('#boards');
  });

  $('board-form').addEventListener('submit', async function (e) {
    e.preventDefault();
    var made = { slug: $('b-slug').value.trim(), name: $('b-name').value.trim() };
    if (!made.name) return say('게시판 이름을 입력해 주세요.', true);
    if (board(made.slug)) return say('이미 쓰고 있는 주소입니다. 다른 주소를 입력해 주세요.', true);
    if ($('b-parent').value) made.parent = $('b-parent').value;
    if (await run(async function () {
      await commit('게시판 추가: ' + made.name, [{ path: BOARDS, text: write(boards.concat(made)) }]); await load();
    }, '게시판을 만들고 있습니다.', '게시판을 만들었습니다.' + LIVE)) { e.target.reset(); go('#boards'); }
  });

  $('view-edit').addEventListener('submit', async function (e) {
    e.preventDefault();
    var values = { title: $('f-title').value.trim(), date: $('f-date').value.slice(0, 16), body: $('f-body').value, categories: chain($('f-board').value) };
    if (!values.title) return say('제목을 입력해 주세요.', true);
    var post = editing;
    /* 게시판을 바꾸지 않았다면 원래 분류를 그대로 둔다. */
    if (post && boardOf(post) === $('f-board').value) values.categories = post.categories;
    if (await run(async function () {
      var path = post ? post.path : '_posts/' + values.date.slice(0, 10) + '-post-' + Date.now().toString(36) + '.md';
      var changes = images.filter(function (i) { return values.body.indexOf(i.url) >= 0; }).map(function (i) { return { path: i.url.slice(1), base64: i.base64 }; });
      changes.push({ path: path, text: serialize(post, values) });
      await commit((post ? '글 수정: ' : '글 추가: ') + values.title, changes); await load();
    }, '저장하고 있습니다.', '저장했습니다.' + LIVE)) go('#posts');
  });
  $('edit-delete').addEventListener('click', function () { removePost(editing); });

  $('f-image').addEventListener('change', async function () {
    var box = $('f-body');
    for (var file of Array.from(this.files)) {
      var ext = { 'image/png': 'png', 'image/jpeg': 'jpg', 'image/gif': 'gif', 'image/webp': 'webp' }[file.type];
      if (!ext) { say(file.name + ' 파일은 지원하지 않는 형식입니다.', true); continue; }
      if (file.size > MAX_IMAGE) { say(file.name + ' 파일이 5MB를 넘습니다. 크기를 줄여 주세요.', true); continue; }
      var image = { url: '/assets/images/uploads/' + Date.now().toString(36) + '-' + Math.random().toString(36).slice(2, 7) + '.' + ext, base64: toBase64(new Uint8Array(await file.arrayBuffer())), type: file.type };
      images.push(image); dirty = true;
      box.setRangeText('\n![' + file.name.replace(/\.[^.]+$/, '').replace(/[\[\]]/g, '') + '](' + image.url + ')\n', box.selectionStart, box.selectionEnd, 'end');
    }
    this.value = '';
  });
  $('preview-btn').addEventListener('click', function () {
    run(async function () {
      var html = await api('/markdown', { method: 'POST', text: true, body: { text: $('f-body').value || ' ', mode: 'gfm' } });
      images.forEach(function (i) { html = html.split(i.url).join('data:' + i.type + ';base64,' + i.base64); });
      $('preview').srcdoc = '<!DOCTYPE html><meta charset="utf-8"><style>body{font:16px/1.7 sans-serif;margin:20px;color:#222}img{max-width:100%}pre{overflow:auto;background:#f6f6f6;padding:12px}blockquote{margin:0;padding-left:12px;border-left:4px solid #ccc;color:#666}</style>' + html;
      $('preview').hidden = false;
    }, '미리보기를 만들고 있습니다.', '');
  });

  /* ---------- 로그인 ---------- */
  function show(name) { ['gate', 'login', 'app'].forEach(function (v) { $(v).hidden = v !== name; }); }
  function lock() {
    token = ''; pin = ''; store('sessionStorage', '');
    $('token').value = ''; $('pin').value = '';
    show('gate');
  }
  function logout(keepMessage) {
    token = ''; store('sessionStorage', ''); store('localStorage', ''); $('token').value = '';
    show(pin ? 'login' : 'gate');
    if (!keepMessage) say('이 브라우저에 저장한 토큰을 지웠습니다.');
  }
  async function start() {
    var ok = await run(load, '글과 게시판을 불러오고 있습니다.', '');
    if (ok) { store('sessionStorage', token); show('app'); route(); }
    else if (pin) show('login');
    else show('gate');
    return ok;
  }
  $('gate').addEventListener('submit', async function (e) {
    e.preventDefault();
    pin = $('pin').value; $('pin').value = '';
    var right = false;
    if (!await run(async function () { right = await checkPin(); }, '비밀번호를 확인하고 있습니다.', '')) { pin = ''; return; }
    if (!right) { pin = ''; say('비밀번호가 맞지 않습니다.', true); $('pin').focus(); return; }
    token = saved('localStorage') ? await unseal(saved('localStorage')) : '';
    if (token) start(); else { show('login'); $('token').focus(); }
  });
  $('login').addEventListener('submit', async function (e) {
    e.preventDefault();
    token = $('token').value.trim();
    if (!await start()) return;
    $('token').value = '';
    store('localStorage', $('remember').checked ? await seal(token) : '');
  });
  function leave(work) {
    return function () {
      if (dirty && !confirm('저장하지 않은 내용이 있습니다. 나갈까요?')) return;
      dirty = false; work();
    };
  }
  $('lock').addEventListener('click', leave(function () { lock(); say('잠갔습니다.'); }));
  $('logout').addEventListener('click', leave(function () { logout(); }));
  $('filter').addEventListener('change', showPosts);
  $('view-edit').addEventListener('input', function () { dirty = true; });
  window.addEventListener('beforeunload', function (e) { if (dirty) e.preventDefault(); });
  var last = location.hash;
  window.addEventListener('hashchange', function () {
    if (dirty && !confirm('저장하지 않은 내용이 있습니다. 이동할까요?')) { history.replaceState(null, '', last || '#posts'); return; }
    last = location.hash; if (!busy && !keep) say(''); keep = false; route();
  });

  /* 같은 탭에서 이미 들어왔다면 비밀번호를 다시 묻지 않는다. */
  token = saved('sessionStorage');
  if (token) start(); else show('gate');
})();
