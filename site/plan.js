'use strict';
(async()=>{
 const $=id=>document.getElementById(id);
 try{
  const response=await fetch('/api/project-plan',{cache:'no-store'});if(!response.ok)throw Error();const p=await response.json();
  $('connection').textContent='Current record · '+p.updated;
  $('pause').textContent=p.experiment_status==='paused_by_user'?'Model experiments paused. Planning and cleanup continue.':p.experiment_status.replaceAll('_',' ');
  $('goal').textContent=p.north_star;$('focus').textContent=p.working_focus;
  $('focus-status').textContent=p.focus_status==='confirmed_by_user'?'Confirmed by you. The detailed contract and benchmark still need to be fixed before experiments resume.':p.focus_status==='provisional_pending_user_preference'?'Provisional: the first-product preference is still pending.':p.focus_status.replaceAll('_',' ');
  for(const m of p.milestones){const li=document.createElement('li');if(m.id===p.current_work)li.setAttribute('aria-current','step');const title=document.createElement('strong'),status=document.createElement('small'),exit=document.createElement('p');title.textContent=m.id+' · '+m.title;status.textContent=m.status==='active'?'Active now':m.status==='complete'?'Completed':'Queued';exit.textContent='Exit gate: '+m.exit;li.append(title,status,exit);$('milestones').append(li);}
  const r=p.latest_result;$('latest').textContent=`No qualified release. On ${r.cohort}, useful accepted answers were ${r.candidate.useful_correct}/${r.supported} for the latest candidate versus ${r.baseline.useful_correct}/${r.supported} for its matched baseline; unsupported acceptance was ${r.candidate.unsupported_accepted}/${r.unsupported} versus ${r.baseline.unsupported_accepted}/${r.unsupported}. The candidate was rejected.`;
  for(const m of p.models){const li=document.createElement('li'),title=document.createElement('strong'),detail=document.createElement('small');title.textContent=m.id;detail.textContent=m.role+' · '+m.status.replaceAll('_',' ');li.append(title,detail);$('models').append(li);}
  $('overview').hidden=false;
 }catch(e){$('connection').textContent='Could not load the current plan. Reload the page; do not infer status from an older research chapter.';}
})();
