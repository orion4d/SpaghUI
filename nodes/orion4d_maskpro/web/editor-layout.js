/* Independent docks: toolbar, layers, tool specifications, canvas, global tools. */
(() => {
  const $=id=>document.getElementById(id), app=$('app'), toolbar=$('toolPalette'), specs=$('toolSettings');
  const {t}=window.MaskProI18n;
  const create=(tag,id,html='')=>{const n=document.createElement(tag);n.id=id;n.innerHTML=html;return n;};
  toolbar.querySelectorAll('button').forEach(button=>{
    button.setAttribute('aria-label',button.title);
    button.querySelector('svg').setAttribute('aria-hidden','true');
  });
  addSelectionOptions();
  function addSelectionOptions(){
    for (const prefix of ['lasso','poly','ell','rect']){
      const auto=$(prefix+'Autofill');
      const label=create('label',prefix+'AddLabel',`<input type="checkbox" id="${prefix}Add"> Add`);
      label.className='chk add-option';
      label.title='Ajouter à la sélection actuelle';
      auto.parentElement.after(label);
      auto.onchange=()=>{ $(prefix+'Add').disabled=auto.checked; };
    }
  }
  const eraser=$('eraseToggle');eraser.className='btn';eraser.textContent='Gomme (X)';
  const brush=specs.querySelector('[data-toolcfg="brush"]');
  const brushModes=create('div','brushModes','<button id="brushPaint" class="btn on" type="button">Pinceau (B)</button>');brushModes.className='layer-actions';brushModes.appendChild(eraser);brush.insertBefore(brushModes,brush.children[1]);
  const layerPanel=$('layerPanel'),layers=create('details','layerDock','<summary title="Déplier / replier les calques">CALQUES <span>▾</span></summary>');layers.open=true;layers.appendChild(layerPanel);
  layerPanel.querySelector('h3').remove();
  layerPanel.querySelector('.layer-actions').appendChild($('pathNew'));
  layers.appendChild($('viewPanel'));
  const globals=create('aside','globalSettings','<div class="dock-heading"><strong>GLOBAL TOOLS &amp; AI</strong><button id="globalClose" class="btn" title="Replier">×</button></div>');
  [$('aiToggle'),$('aiTools'),$('globalTools')].forEach(n=>globals.appendChild(n));
  const workspace=create('section','canvasWorkspace');app.insertBefore(workspace,$('center'));workspace.appendChild($('center'));
  const builder=$('builderSettings');builder.classList.remove('toolcfg');builder.setAttribute('role','toolbar');builder.setAttribute('aria-label','Shape Builder');workspace.appendChild(builder);
  builder.querySelector('h3').textContent='Shape Builder';builder.querySelector('p').classList.add('builder-help');
  const title=create('div','specHeading','<strong id="specTitle">RÉGLAGES</strong><button id="specClose" class="btn" title="Replier les réglages">×</button>');title.className='dock-heading';specs.prepend(title);
  const hand=create('section','handSettings','<h3>MAIN</h3><p class="muted">Glissez pour déplacer la vue. Espace active temporairement la main.</p><div class="layer-actions"><button id="handFit" class="btn">Ajuster à la fenêtre</button><button id="handActual" class="btn">100 %</button><button id="handCenter" class="btn">Recentrer</button></div>');hand.className='toolcfg';hand.dataset.toolcfg='hand';specs.appendChild(hand);
  const lasso=create('section','lassoSettings','<h3>LASSO</h3><div class="setting-group"><label for="lassoMode">Outil</label><select id="lassoMode"><option value="lasso">Lasso libre</option><option value="poly">Lasso polygonal</option></select></div>');lasso.className='toolcfg';lasso.dataset.toolcfg='lasso';
  ['lasso','poly'].forEach(mode=>{const n=specs.querySelector(`[data-toolcfg="${mode}"]`);n.classList.remove('toolcfg');n.removeAttribute('data-toolcfg');n.dataset.lassoMode=mode;n.querySelector('h3').remove();lasso.appendChild(n);});specs.appendChild(lasso);
  app.insertBefore(layers,workspace);app.insertBefore(specs,workspace);app.appendChild(globals);
  let specOpen=false,current='brush',globalOpen=true,clickedOpen=false,globalWidth=340;
  const vectorTools=new Set(['pen','pointAdd','pointDelete','pointConvert','pointSelect','segmentSelect','pathSelect']);
  const labels={brush:'Pinceau / Gomme',pen:'Plume',hand:'Main',lasso:'Lasso',ellipse:'Ellipse',rect:'Rectangle',grad:'Dégradé',wand:'Baguette magique'};
  const family=tool=>tool==='pathSelect'?'pathSelect':vectorTools.has(tool)?'pen':tool==='poly'?'lasso':tool;
  const shortcuts={
    sam:['Clic Include','Maj Rectangle','Entrée Apply','Échap Brush'],
    brush:['B Pinceau','X Gomme','R Transformer'],
    hand:['H Main','Glisser Déplacer la vue','Molette Zoom'],
    pen:['P Plume','Ctrl Direct','Alt Convertir','Ctrl+Alt Segment','Entrée Terminer','F Shape Builder'],
    pathSelect:['V Tracés','Maj Sélection multiple','D Points','Suppr Retirer','Échap Désélectionner'],
    builder:['F Shape Builder','Alt Retirer','Entrée Créer le masque','Échap Effacer'],
    transform:['R Transformer','Intérieur Déplacer','Coins Taille','Poignée Rotation','Maj Contraindre','Entrée Valider','Échap Annuler le geste'],
    lasso:['L Lasso libre','K Polygonal','Maj Ajouter','Ctrl+Maj Retirer'],
    poly:['K Lasso polygonal','L Libre','Clic Premier point pour fermer','Maj Ajouter','Ctrl+Maj Retirer'],
    rect:['S Rectangle','Ctrl Carré','Alt Centre','Maj Ajouter','Ctrl+Maj Retirer'],
    ellipse:['E Ellipse','Ctrl Cercle','Alt Centre','Maj Ajouter','Ctrl+Maj Retirer'],
    grad:['G Dégradé','Glisser Direction'],
    wand:['W Baguette magique','Double-clic Réglages'],
    zoom:['Z Zoom','Alt Dézoomer','Molette Zoom au pointeur']
  };
  let temporary=false,selected=false;
  function showShortcuts(){
    const active=temporary?'hand':current;
    const items=[...(shortcuts[active]||shortcuts[family(active)])];
    if(selected) items.push('A Remplir','Ctrl+D Désélectionner');
    if(active!=='hand') items.push('Espace Main');
    items.push('M Masque seul','Ctrl+Z Annuler','Ctrl+Y Rétablir');
    $('shortcutBar').replaceChildren(...items.map(item=>{
      const [key,...text]=item.split(' ');
      const span=document.createElement('span');span.className='key';
      const kbd=document.createElement('b');kbd.textContent=t(key);
      span.append(kbd,t(text.join(' ')));return span;
    }));
    const name=vectorTools.has(active)&&active!=='pathSelect'?'pen':active==='poly'?'lasso':active;
    toolbar.querySelectorAll('[data-tool]').forEach(n=>{
      n.classList.toggle('active',n.dataset.tool===name);
      n.setAttribute('aria-pressed',String(n.dataset.tool===name));
    });
  }
  function resize(){app.style.setProperty('--layer-width',layers.open?'270px':'36px');app.style.setProperty('--spec-width',specOpen?'290px':'0px');app.style.setProperty('--global-width',globalOpen?`${globalWidth}px`:'0px');app.style.setProperty('--global-resizer',globalOpen?'8px':'0px');window.dispatchEvent(new Event('maskpro:layout'));}
  function render(){
    const group=family(current);specs.hidden=!specOpen;specs.querySelectorAll('.toolcfg').forEach(n=>n.style.display=n.dataset.toolcfg===group?'block':'none');
    $('pathSettings').style.display=group==='pen'?'block':'none';$('specTitle').textContent=t(labels[group]||'Réglages');
    lasso.querySelectorAll('[data-lasso-mode]').forEach(n=>n.hidden=n.dataset.lassoMode!==current);if(group==='lasso')$('lassoMode').value=current;
    builder.hidden=current!=='builder';globals.hidden=!globalOpen;$('resizer').hidden=!globalOpen;$('toolboxBtn').classList.toggle('on',globalOpen);$('toolboxBtn').setAttribute('aria-expanded',String(globalOpen));
    showShortcuts();
    document.querySelectorAll('[data-path-mode]').forEach(n=>{const on=n.dataset.pathMode===current;n.classList.toggle('on',on);n.setAttribute('aria-pressed',String(on));});
    $('pathActiveTool').textContent=t({pen:'Plume',pointAdd:'Plume +',pointDelete:'Plume −',pointConvert:'Convertir',pointSelect:'Direct',segmentSelect:'Segment',pathSelect:'Path'}[current]||'Plume');
    resize();
  }
  layers.addEventListener('toggle',resize);$('specClose').onclick=()=>{specOpen=false;render();};
  $('globalClose').onclick=()=>{globalOpen=false;render();};
  window.MaskProLayout={setGlobalWidth:width=>{globalWidth=width;resize();},beginToolClick:name=>{clickedOpen=specOpen&&family(current)===family(name);},setTool:name=>{current=name;if(!labels[family(name)])specOpen=false;render();},toggleSpecs:name=>{if(!labels[family(name)])return;current=name;specOpen=!clickedOpen;render();},openSpecs:()=>{specOpen=true;render();},toggleGlobal:()=>{globalOpen=!globalOpen;render();}};
  window.MaskProLayout.temporaryHand=on=>{temporary=on;showShortcuts();};
  window.MaskProLayout.selection=on=>{if(selected!==on){selected=on;showShortcuts();}};
  window.addEventListener('maskpro:language',render);
  window.MaskProI18n.mount();
  render();
})();
