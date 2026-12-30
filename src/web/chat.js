'use strict';
// Each backend has its own in-memory threads. No persistence or remote requests.
(() => {
  const page = $('chatPage'), input = $('message'), scroll = $('chatScroll');
  const conversations = new Map();
  let backend = '', current = null, jobId = '', status = '', follow = true;
  const title = chat => chat.turns[0]?.q.trim().replace(/\s+/g,' ').slice(0,45) || '新对话';
  const fresh = () => ({ turns: [], draft: '', usage: '' });
  const busy = () => !!(jobId || active || switching || ocrBusy || busyEdit || stopped);
  const thread = () => conversations.get(backend);
  const modelName = () => info?.backends.find(item => item.id === backend)?.name || '本地模型';
  const error = text => {
    $('chatError').textContent = text;
    $('chatError').hidden = !text;
  };
  const more = () => current?.turns.at(-1);
  const bottom = () => {
    if (!page.hidden && follow) scroll.scrollTop = scroll.scrollHeight;
  };
  scroll.onscroll = () => { follow = scroll.scrollTop + scroll.clientHeight >= scroll.scrollHeight - 52; };

  function sidebar(open) {
    page.classList.toggle('sidebar-open',open);
    $('chatMenu').setAttribute('aria-expanded',String(open));
    $('chatShade').hidden = !open;
  }
  $('chatMenu').onclick = () => sidebar(!page.classList.contains('sidebar-open'));
  $('chatShade').onclick = () => sidebar(false);
  document.addEventListener('keydown', e => { if (e.key === 'Escape') sidebar(false); });

  function resize() {
    input.style.height = 'auto';
    input.style.height = Math.min(input.scrollHeight,180) + 'px';
  }

  function update() {
    const locked = busy() || !info || !current;
    $('newChat').disabled = $('chatPlus').disabled = locked;
    $('sendMessage').hidden = !!jobId;
    $('sendMessage').disabled = locked || !input.value.trim();
    $('stopChat').hidden = !jobId;
    $('chatNote').textContent = jobId ? status : active ? '工作台正在答题，请稍候' :
      !info ? '等待本机模型服务' : 'Enter 发送，Shift + Enter 换行';
    input.readOnly = !!jobId;
    $('chatModel').textContent = modelName() + '　·　离线 CPU';
    $('chatUsage').textContent = current?.usage || '仅本页保存，刷新后清空';
    for (const button of page.querySelectorAll('.thread-row button, .continue-answer')) button.disabled = locked;
  }

  function renderList() {
    const list=$('chatList');
    list.replaceChildren();
    if (!current) return;
    $('chatTitle').textContent = title(current);
    for (const chat of thread().list) {
      const row = el('div','');
      row.className = 'thread-row' + (chat === current ? ' current' : '');
      const item = el('button',title(chat));
      item.title = title(chat);
      if (chat === current) item.setAttribute('aria-current','true');
      item.onclick = () => select(chat);
      row.append(item);
      if (chat.turns.length || chat.draft || thread().list.length>1) {
        const del = el('button','×');
        del.title = '删除对话';
        del.className = 'thread-delete';
        del.setAttribute('aria-label','删除对话 '+title(chat));
        del.onclick = () => {
          if (busy() || !confirm('删除这段对话？')) return;
          const group = thread();
          group.list.splice(group.list.indexOf(chat),1);
          if (!group.list.length) group.list.push(fresh());
          if (chat === current) select(group.list[0]);
          else renderList();
        };
        row.append(del);
      }
      list.append(row);
    }
  }

  function format(node, text) {
    node.replaceChildren();
    const fence = String.fromCharCode(96).repeat(3);
    text.split(fence).forEach((part, i) => {
      if (i%2) {
        node.append(el('pre',part.replace(/^[\w.+#-]*\n/,'')));
        return;
      }
      for (const bit of part.split(/(\*\*[^*\n]+\*\*|\x60[^\x60\n]+\x60)/g)) {
        if (/^\*\*[^*]+\*\*$/.test(bit)) node.append(el('strong',bit.slice(2,-2)));
        else if (/^\x60[^\x60]+\x60$/.test(bit)) node.append(el('code',bit.slice(1,-1)));
        else node.append(document.createTextNode(bit));
      }
    });
  }

  function renderMessages() {
    const list=$('messages');
    list.replaceChildren();
    $('chatWelcome').hidden = !!current?.turns.length;
    if (!current) return;
    for (const t of current.turns) {
      const row = el('article','');
      row.className = 'chat-turn';
      const user = el('div', t.q);
      user.className = 'chat-question';
      const by = el('div','');
      by.className = 'chat-person';
      const icon=el('span','');
      icon.className = 'chat-avatar';
      icon.append($('chatTab').querySelector('svg').cloneNode(true));
      by.append(icon,el('span',modelName()));
      const answer=el('div','');
      answer.className = 'chat-reply';
      if (t.reply) format(answer,t.reply);
      else if (t.status==='pending') {
        answer.classList.add('pending');
        answer.textContent = '正在生成…';
      } else answer.textContent = t.status==='cancelled' ? '已停止生成。' : '未获得回答。';
      row.append(user,by,answer);
      if (t.status!=='pending') {
        const actions = el('div','');
        actions.className = 'turn-tools';
        if (t.reply) {
          const copy=el('button','复制回答');
          copy.onclick=async () => {
            try {
              await navigator.clipboard.writeText(t.reply);
              copy.textContent='已复制';
              setTimeout(()=>{copy.textContent='复制回答';},1300);
            } catch { error('无法写入剪贴板，请选中文本复制。'); }
          };
          actions.append(copy);
        }
        if (t.status!=='done' && t===more()) {
          const resume=el('button',t.reply?'继续生成':'重试');
          resume.className='continue-answer';
          resume.onclick=()=>send(true);
          actions.append(resume);
        }
        const state={done:'',limit:'已达输出上限',cancelled:'已停止',interrupted:'连接中断',review:'未完成'};
        actions.append(el('span',[state[t.status],t.seconds ? t.seconds.toFixed(1)+' 秒':''].filter(Boolean).join(' · ')));
        row.append(actions);
      }
      list.append(row);
    }
  }

  function select(chat) {
    if (jobId) return;
    thread().active = current = chat;
    input.value = current.draft;
    sidebar(false);
    error('');
    renderList();
    renderMessages();
    resize();
    update();
    follow = true;
    bottom();
    if (!page.hidden) input.focus({preventScroll:true});
  }
  function newChat() {
    if (busy() || !current) return;
    const group=thread();
    const empty=group.list.find(c=>!c.turns.length&&!c.draft);
    const chat=empty||fresh();
    if (empty) group.list.splice(group.list.indexOf(empty),1);
    group.list.unshift(chat);
    select(chat);
  }
  $('newChat').onclick = $('chatPlus').onclick = newChat;

  function sync() {
    if (info && info.active!==backend && !jobId) {
      backend=info.active;
      if (!conversations.has(backend)) {
        const blank=fresh();
        conversations.set(backend,{list:[blank],active:blank});
      }
      select(thread().active);
    }
    update();
  }

  function navigate() {
    const show=location.hash==='#chat' && !stopped;
    $('studyPage').hidden=show;
    document.querySelector('footer').hidden=show;
    page.hidden=!show;
    document.body.classList.toggle('chat-open',show);
    $('studyTab').removeAttribute('aria-current');
    $('chatTab').removeAttribute('aria-current');
    $(show?'chatTab':'studyTab').setAttribute('aria-current','page');
    document.title = show ? '直接问答 · GPU Flow' : 'GPU Flow · GPU 解题工作台';
    sidebar(false);
    if (show) {
      sync();
      resize();
      follow=true;
      bottom();
      input.focus({preventScroll:true});
    }
  }
  addEventListener('hashchange',navigate);
  document.addEventListener('workbench-state',sync);
  input.oninput=()=>{ if(current)current.draft=input.value; resize();update(); };
  input.onkeydown=e=>{
    if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing&&e.keyCode!==229) {
      e.preventDefault();
      send(false);
    }
  };
  $('chatForm').onsubmit=e=>{e.preventDefault();send(false);};
  for(const btn of $('suggestions').querySelectorAll('button'))btn.onclick=()=>{
    input.value=btn.textContent; input.oninput();input.focus();
  };

  function recent(turns) {
    const history=[],encoder=new TextEncoder();
    let bytes=0;
    for(const t of turns.filter(t=>t.status==='done'&&t.reply.trim()).slice(-16).reverse()){
      const data={q:t.q,reply:t.reply};
      bytes+=encoder.encode(JSON.stringify(data)).length;
      if(bytes>140000||t.reply.length>24000)break;
      history.unshift(data);
    }
    return history;
  }

  async function send(resume) {
    if (busy()||!current||!info) return;
    const prompt=resume?more()?.q:input.value.trim();
    if (!prompt) return;
    const t=resume?more():{q:prompt,reply:'',seconds:0};
    if(!resume){
      current.turns.push(t);
      current.draft=input.value='';
      const chats=thread().list;
      chats.splice(chats.indexOf(current),1); chats.unshift(current);
    }
    const prefix=t.reply;
    t.status='pending';
    jobId=crypto.randomUUID();
    chatRunning=true;
    status='正在准备本地模型…';
    error('');
    renderList();renderMessages();resize();controls();
    follow=true;bottom();
    const responseNode=$('messages').lastElementChild.querySelector('.chat-reply');
    const start=performance.now();
    $('stopChat').disabled=false;
    try {
      const resp=await post('/solve',{
        q:prompt,workflow:'ask',mode:'model',provider:info.preferred,backend:backend,
        history:recent(current.turns.slice(0,-1)),continue:prefix.slice(-2400),id:jobId
      });
      await readEvents(resp,e=>{
        if(e.event==='error')throw new Error(e.error);
        if(e.event==='chat_context'){
          current.usage='本轮参考 '+e.turns+' 轮历史'+(e.turns<current.turns.filter(x=>x.status==='done').length?' · 较早内容已省略':'');
          status='正在回答…';update();
        }
        if(e.event==='delta'){
          if(!t.reply){responseNode.textContent='';responseNode.classList.remove('pending');}
          t.reply+=e.text;
          responseNode.append(document.createTextNode(e.text));
          bottom();
        }
        if(e.event==='result'){
          t.reply=prefix.slice(0,Math.max(0,prefix.length-2400))+e.proof;
          t.status=e.status;
        }
        if(e.event==='cancelled')t.status='cancelled';
      });
    }catch(err){
      t.status='interrupted';
      error(err.message);
      pendingRefresh=true;
    }finally{
      t.seconds+=(performance.now()-start)/1000;
      jobId='';chatRunning=false;
      renderMessages();controls();bottom();
      if(!page.hidden)input.focus({preventScroll:true});
      modelPolicy.channel?.postMessage('activity');
      if(pendingRefresh)refreshInfo();
    }
  }

  $('stopChat').onclick=async()=>{
    if(!jobId)return;
    const id=jobId;
    $('stopChat').disabled=true;
    try{
      const result=await post('/cancel',{id});
      if(jobId===id&&!result.stopped)$('stopChat').disabled=false;
    }catch(err){
      if(jobId===id){error(err.message);$('stopChat').disabled=false;}
    }
  };
  navigate();
  sync();
})();
