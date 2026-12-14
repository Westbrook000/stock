(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.CaisenPatternChart=api})(typeof globalThis!=='undefined'?globalThis:this,function(){
  const labels={bull_flag:['推动起点','前高','整理低点1','整理高点','整理低点2'],bear_flag:['推动起点','前低','整理高点1','整理低点','整理高点2'],w_bottom:['左底','颈线拐点','右底'],m_top:['左顶','颈线拐点','右顶'],inverse_head_shoulders:['左肩','颈线左点','头部','颈线右点','右肩'],head_shoulders:['左肩','颈线左点','头部','颈线右点','右肩']};
  const bullFlagV2Labels={3:['推动起点','前高','整理低点'],4:['推动起点','前高','整理低点','通道冻结']};
  const mainLabels={w_bottom:['左底','右底'],inverse_head_shoulders:['左肩','头部','右肩'],triangle_bottom:['左底','上折点1','中底','上折点2','右底']};
  function patternGeometry(data,pattern){
    const bars=data._bars||[],points=pattern.key_points||{};
    const evidence=pattern.evidence||[];
    const values=Object.fromEntries(evidence.map(e=>[e.code,e.value]));
    const main=Boolean(evidence.some(item=>item.code==='main_structure'&&item.value?.role==='main'));
    const isFlagV2=pattern.pattern_type==='bull_flag'&&(points.pivot_scale==='flag_v2'||values.flag_geometry?.version==='v2');
    const isTriangleTopV8=pattern.pattern_type==='triangle_top'&&Boolean(values.triangle_geometry);
    const pointLabels=main?mainLabels[pattern.pattern_type]:labels[pattern.pattern_type];
    const byDate=new Map(bars.map((bar,i)=>[bar.date,i]));
    // Historical and current patterns can store indices in different windows.
    // Recover the line's origin from anchors that contain both a date and an index.
    const anchorOffsets=new Set();
    for(const [key,value] of Object.entries(points)){
      if(!/^pivot_\d+_index$/.test(key)||!Number.isInteger(value))continue;
      const base=key.slice(0,-6),chartIndex=byDate.get(points[base+'_date']||points[base]?.date);
      if(Number.isInteger(chartIndex))anchorOffsets.add(chartIndex-value);
    }
    const fallbackOffset=Number.isInteger(pattern.chart_offset)?pattern.chart_offset:(data._chart_offset||0);
    const offset=anchorOffsets.size===1?anchorOffsets.values().next().value:fallbackOffset;
    const indexOf=(value)=>value?.date?byDate.get(value.date):(Number.isInteger(value?.index)?value.index+offset:undefined);
    const isSupportSpring=pattern.pattern_type==='support_spring';
    const rawAnchors=Object.entries(points).filter(([key,value])=>/^pivot_\d+_index$/.test(key)&&Number.isInteger(value)).map(([key,value])=>{
      const base=key.slice(0,-6);
      const ordinal=Number(key.match(/\d+/)[0])-1;
      const date=points[base+'_date']||points[base]?.date;
      return {index:date?byDate.get(date):value+offset,price:Number(points[base]?.price??points[base]??points[base+'_price']),kind:points[base+'_kind']||points[base]?.kind||null,ordinal};
    }).sort((a,b)=>a.index-b.index||a.ordinal-b.ordinal);
    let upperTouch=0,lowerTouch=0;
    const anchors=rawAnchors.map(item=>{
      let name;
      if(isSupportSpring)name=`支撑触点${item.ordinal+1}`;
      else if(isFlagV2&&bullFlagV2Labels[rawAnchors.length])name=bullFlagV2Labels[rawAnchors.length][item.ordinal]||`结构点${item.ordinal+1}`;
      else if(isTriangleTopV8&&item.kind==='high')name=`上轨触点${++upperTouch}`;
      else if(isTriangleTopV8&&item.kind==='low')name=`下轨触点${++lowerTouch}`;
      else name=(pointLabels?.length===rawAnchors.length?pointLabels[item.ordinal]:null)||`结构点${item.ordinal+1}`;
      return {index:item.index,price:item.price,name};
    });
    if(!anchors.length||anchors.some(p=>!bars[p.index]||!Number.isFinite(p.price)))throw new Error('缺少该历史形态对应的K线或结构点');
    const lifecycle=values.joint_lifecycle||null;
    const markers=[];
    if(isSupportSpring){
      if(values.spring_reclaim){
        const sr=values.spring_reclaim;
        const startIdx=byDate.get(sr.breakdown_start_date),lowIdx=byDate.get(sr.breakdown_min_low_date),recIdx=byDate.get(sr.reclaim_date);
        if(startIdx!==undefined&&bars[startIdx])markers.push({index:startIdx,price:bars[startIdx].close,name:'跌破起始'});
        if(lowIdx!==undefined&&bars[lowIdx])markers.push({index:lowIdx,price:Number(sr.breakdown_min_low??bars[lowIdx].low),name:'破底最低'});
        if(recIdx!==undefined&&bars[recIdx])markers.push({index:recIdx,price:Number(sr.reclaim_close??bars[recIdx].close),name:'收盘收回'});
      }else if(values.spring_breakdown){
        const sb=values.spring_breakdown;
        const startIdx=byDate.get(sb.breakdown_start_date),lowIdx=byDate.get(sb.breakdown_min_low_date);
        if(startIdx!==undefined&&bars[startIdx])markers.push({index:startIdx,price:bars[startIdx].close,name:'跌破起始'});
        if(lowIdx!==undefined&&bars[lowIdx])markers.push({index:lowIdx,price:Number(sb.breakdown_min_low??bars[lowIdx].low),name:'破底最低'});
      }
      if(pattern.state==='invalidated'&&values.structure_invalidation){
        const invIdx=indexOf(values.structure_invalidation);
        if(invIdx!==undefined&&bars[invIdx])markers.push({index:invIdx,price:Number(values.structure_invalidation.price??values.structure_invalidation.level??bars[invIdx].close),name:'结构失效'});
      }
    }else if(!lifecycle){
      const confirmation=evidence.find(e=>e.code==='close_confirmation')?.value;
      const ci=pattern.confirmation_date?byDate.get(pattern.confirmation_date):undefined;
      if(ci!==undefined&&confirmation!==false){
        markers.push({index:ci,price:bars[ci].close,name:'价格确认'});
      }
      const terminalNames={target_reached:'目标已达',structure_invalidation:'结构失效',neckline_invalidation:'颈线失效',neckline_projection_invalidation:'颈线失效',followthrough_confirmed:'后续边界确认'};
      for(const e of evidence){if(!terminalNames[e.code])continue;const index=indexOf(e.value);if(index===undefined||!bars[index])throw new Error('缺少该形态结束位置的K线');markers.push({index,price:Number(e.value.price??e.value.level??bars[index].close),name:terminalNames[e.code]})}
    }
    for(const e of evidence){
      const value=e.value||{};
      const tests=e.code==='neckline_test'?[value]:e.code==='neckline_tests'?(Array.isArray(value)?value:[]):[];
      for(const test of tests){const index=byDate.get(test.pivot_date||test.date);if(index!==undefined)markers.push({index,price:Number(test.level??bars[index].close),name:`颈线测试 · ${test.group_id||'未分组'}`})}
      if(!lifecycle&&e.code==='neckline_selection'){for(const test of value.older_pressure_tests||[]){const index=byDate.get(test.date);if(index!==undefined)markers.push({index,price:Number(test.level??bars[index].close),name:'更早压力参考'})}}
      if(!lifecycle&&e.code==='neckline_breakout'){const index=byDate.get(value.date);if(index!==undefined&&!markers.some(marker=>marker.index===index&&marker.name.includes('确认')))markers.push({index,price:Number(value.close??bars[index].close),name:'颈线收盘确认'})}
      if(!lifecycle&&e.code==='weak_crossings'){for(const crossing of Array.isArray(value)?value:[]){const index=byDate.get(crossing.date);if(index!==undefined)markers.push({index,price:Number(crossing.close??crossing.price??bars[index].close),name:'弱穿越'})}}
    }
    if(!lifecycle&&pattern.state==='invalidated'&&!markers.some(m=>m.name.includes('失效'))){
      const value=evidence.find(e=>e.code==='data_discontinuity')?.value,index=indexOf(value);
      if(index!==undefined&&bars[index])markers.push({index,price:Number(value.level??bars[index].close),name:'行情分段结束'});
    }
    if(lifecycle&&!isSupportSpring){
      const lifecycleDates=[
        [lifecycle.line_known_at,'边界已知'],
        [lifecycle.instance_discovered_at||lifecycle.paired_at,
          lifecycle.paired_at_status==='unknown_legacy_discovery_date'?'实例发现时间未知':'实例配对']
      ];
      for(const [date,label] of lifecycleDates){
        const index=byDate.get(date);
        if(index!==undefined)markers.push({index,price:bars[index].close,name:`${label} ${date}`});
      }
      const eventLabels={confirmed:'形态确认',expired:'形态过期',invalidated:'结构失效',
        target_reached:'目标已达',weak_crossing:'弱穿越',rejected_too_early:'过早突破拒绝'};
      const seenKinds=new Set();
      for(const event of lifecycle.events||[]){
        if(!lifecycle.instance_id||!lifecycle.boundary_version_id)continue;
        if(event.instance_id!==lifecycle.instance_id||event.boundary_version_id!==lifecycle.boundary_version_id)continue;
        const label=eventLabels[event.kind];
        if(!label)continue;
        seenKinds.add(event.kind);
        const occurredAt=event.occurred_at||event.date,recordedAt=event.recorded_at||event.date;
        const index=byDate.get(occurredAt);
        if(index===undefined)continue;
        markers.push({index,price:Number(event.close??event.price??event.boundary??bars[index].close),
          name:`${label} · 发生 ${occurredAt} · 记录 ${recordedAt}`});
      }
      for(const [kind,date] of [['confirmed',lifecycle.confirmed_at],['expired',lifecycle.expired_at],
        ['invalidated',lifecycle.invalidated_at],['target_reached',lifecycle.target_reached_at]]){
        if(seenKinds.has(kind)||!date)continue;
        const index=byDate.get(date),label=eventLabels[kind];
        if(index!==undefined)markers.push({index,price:bars[index].close,
          name:`${label} · 发生 ${date} · 记录 ${date}`});
      }
    }
    if(isFlagV2&&values.flag_breakout){
      const fb=values.flag_breakout;
      const exit=values.flag_lifecycle?.events?.find(event=>event.reason==='close_below_dynamic_structure_exit');
      const exitIndex=byDate.get(exit?.date);
      if(exitIndex!==undefined&&Number.isFinite(exit.threshold)){
        markers.push({index:exitIndex,price:exit.threshold,name:'动态结构退出 · 收盘触发'});
      }
      if(fb.flag_breakout_stage==='prior_high_cleared'||fb.measured_target_locked===false){
        const unlockDate=fb.target_unlocked_date||fb.date;
        const unlockIdx=unlockDate?byDate.get(unlockDate):undefined;
        if(unlockIdx!==undefined&&bars[unlockIdx])markers.push({index:unlockIdx,price:Number(fb.prior_high??bars[unlockIdx].close),name:'站上前高 · 目标解锁'});
      }
    }
    if(isTriangleTopV8&&values.triangle_geometry){
      const tg=values.triangle_geometry;
      const rLoIdx=tg.rally_lo0_date?byDate.get(tg.rally_lo0_date):undefined;
      const rHiIdx=tg.rally_hi0_date?byDate.get(tg.rally_hi0_date):undefined;
      if(rLoIdx!==undefined&&bars[rLoIdx])markers.push({index:rLoIdx,price:bars[rLoIdx].low,name:'前推起点'});
      if(rHiIdx!==undefined&&bars[rHiIdx]&&!anchors.some(a=>a.index===rHiIdx))markers.push({index:rHiIdx,price:bars[rHiIdx].high,name:'前推高点'});
    }
    const start=Math.min(...anchors.map(p=>p.index),...markers.map(p=>p.index));
    const end=Math.max(...anchors.map(p=>p.index),...markers.map(p=>p.index));
    const pad=Math.max(10,Math.ceil((end-start+1)*.12));
    const hasLifecycle=evidence.some(item=>item.code==='joint_lifecycle');
    let neckline=pattern.neckline&&!hasLifecycle?Array.from({length:end-start+1},(_,i)=>({index:start+i,price:pattern.neckline.slope*(start+i-offset)+pattern.neckline.intercept})):[];
    const boundaries=neckline.length?[{name:'颈线 / 边界',points:neckline}]:[];
    if(isSupportSpring&&Number.isFinite(Number(values.support_floor?.floor))){
      const floor=Number(values.support_floor.floor);
      const floorEnd=pattern.state==='forming'?Math.max(end,bars.length-1):end;
      boundaries.length=0;
      boundaries.push({name:'水平支撑底',color:'#1f7a6d',width:2,type:'solid',points:[{index:start,price:floor},{index:floorEnd,price:floor}]});
    }
    const selection=values.neckline_selection,mainStructure=values.main_structure||{};
    const instanceBoundary=lifecycle?.boundary;
    const selectedLine=lifecycle?instanceBoundary:selection?.selected_line;
    if(selectedLine&&!isSupportSpring){
      const line=selectedLine;
      const startIndex=byDate.get(selection?.effective_start_date)??(Number.isInteger(selection?.coverage?.start_index)?selection.coverage.start_index+offset:start);
      const coverageEndDate=selection?.coverage?.end_date||selection?.independent_tests?.[0]?.coverage_end_date;
      const coverageEndIndex=byDate.get(coverageEndDate)??(Number.isInteger(selection?.coverage?.end_index)?selection.coverage.end_index+offset:startIndex);
      const lineKnownAt=lifecycle?.line_known_at||selection?.line_frozen_at||selection?.freeze_date;
      const lineKnownIndex=byDate.get(lineKnownAt)??coverageEndIndex;
      const lifecycleEndIndices=(lifecycle?.events||[])
        .filter(event=>lifecycle?.instance_id&&lifecycle?.boundary_version_id
          &&event.instance_id===lifecycle.instance_id
          &&event.boundary_version_id===lifecycle.boundary_version_id)
        .filter(event=>['confirmed','expired','invalidated','target_reached'].includes(event.kind))
        .map(event=>byDate.get(event.occurred_at||event.date)).filter(Number.isInteger);
      const lifecycleEnd=lifecycleEndIndices.length?Math.max(...lifecycleEndIndices):undefined;
      const lifecycleTerminalDate=lifecycle?.confirmed_at||lifecycle?.expired_at||
        lifecycle?.invalidated_at||lifecycle?.target_reached_at;
      const eventEnd=lifecycle?(lifecycleEnd??byDate.get(lifecycleTerminalDate)):
        (pattern.confirmation_date?byDate.get(pattern.confirmation_date):byDate.get(mainStructure.observed_date));
      const projectedEnd=eventEnd??bars.length-1;
      const priceAt=index=>Number(line.slope)*(index-offset)+Number(line.intercept);
      const makeSegment=(from,to,name,color,width,type)=>({name,color,width,type,points:[
        {index:from,price:priceAt(from)},{index:to,price:priceAt(to)}
      ]});
      neckline=[];boundaries.length=0;
      if(coverageEndIndex>=startIndex)boundaries.push(makeSegment(startIndex,coverageEndIndex,'已验证压力区间','#5d4eaa',3,'solid'));
      if(projectedEnd>lineKnownIndex)boundaries.push(makeSegment(lineKnownIndex,projectedEnd,
        lifecycle?.line_known_at?`颈线延伸（边界已知 ${lifecycle.line_known_at}）`:'冻结颈线延伸','#7b73ae',2,'dashed'));
      for(const candidate of (lifecycle?[]:(selection?.candidates||[]).filter(item=>!item.selected).slice(0,3))){
        const from=byDate.get(candidate.coverage_start_date),to=byDate.get(candidate.coverage_end_date);
        if(from===undefined||to===undefined||to<from||!candidate.line)continue;
        const altAt=index=>Number(candidate.line.slope)*(index-offset)+Number(candidate.line.intercept);
        boundaries.push({name:`备选压力线 ${candidate.rank}`,color:'#94a0aa',width:1,type:'dotted',points:[
          {index:from,price:altAt(from)},{index:to,price:altAt(to)}
        ]});
      }
      for(const retired of (lifecycle?[]:(selection?.retired_segments||[]).slice(-3))){
        const candidate=retired.candidate,tests=candidate?.tests||[];
        if(!candidate?.line||!tests.length)continue;
        const from=byDate.get(tests[0].coverage_start_date),to=byDate.get(tests[0].coverage_end_date);
        if(from===undefined||to===undefined||to<from)continue;
        const oldAt=index=>Number(candidate.line.slope)*(index-offset)+Number(candidate.line.intercept);
        boundaries.push({name:`失效压力段 ${retired.breakout_date||''}`,color:'#d27a73',width:1,type:'dotted',points:[
          {index:from,price:oldAt(from)},{index:to,price:oldAt(to)}
        ]});
      }
    }
    if(Number.isFinite(values.box_upper)&&Number.isFinite(values.box_lower)){
      boundaries.length=0;
      for(const [key,name] of [['box_upper','箱体上沿'],['box_lower','箱体下沿']])boundaries.push({name,points:[{index:start,price:values[key]},{index:end,price:values[key]}]});
    }else if((isFlagV2&&values.flag_geometry?.lower_rail&&pattern.neckline)||(isTriangleTopV8&&values.triangle_geometry?.lower_rail&&(values.triangle_geometry?.upper_rail||pattern.neckline))){
      const railEnd=pattern.state==='forming'?Math.max(end,bars.length-1):end;
      const buildRail=(railStart,name,line,color,type)=>({
        name,color,width:2,type,
        points:Array.from({length:Math.max(1,railEnd-railStart+1)},(_,i)=>({
          index:railStart+i,
          price:Number(line.slope)*(railStart+i-offset)+Number(line.intercept)
        }))
      });
      boundaries.length=0;
      if(isFlagV2){
        const fg=values.flag_geometry;
        const hi0Idx=(fg.pole_hi0_date?byDate.get(fg.pole_hi0_date):undefined)??anchors[1]?.index??start;
        boundaries.push(buildRail(hi0Idx,'旗形上轨',pattern.neckline,'#176b87','solid'));
        boundaries.push(buildRail(hi0Idx,'旗形下轨',fg.lower_rail,'#5d4eaa','dashed'));
        const breakout=values.flag_breakout;
        const dynamicExit=breakout?.dynamic_structure_exit;
        if(dynamicExit){
          const confirmedIndex=byDate.get(breakout.date);
          const projectionEnd=pattern.state==='confirmed'?Math.min(bars.length-1,end+pad):railEnd;
          const upper=dynamicExit.upper_rail;
          let atr=dynamicExit.confirmation_atr14,previousClose=dynamicExit.confirmation_close;
          const points=[];
          for(let index=confirmedIndex+1;index<=projectionEnd;index++){
            const railIndex=dynamicExit.confirmation_index+index-confirmedIndex;
            const price=upper.slope*railIndex+upper.intercept-Math.max(2*dynamicExit.tick_size,atr);
            points.push({index,price});
            const {high,low,close}=bars[index];
            const trueRange=Math.max(high-low,Math.abs(high-previousClose),Math.abs(low-previousClose));
            atr+=(trueRange-atr)/14;
            previousClose=close;
          }
          if(points.length)boundaries.push({name:'动态结构退出价',color:'#b45309',width:2,type:'dashed',points});
        }else if(Number.isFinite(breakout?.structure_exit_price)){
          const attemptIdx=byDate.get(breakout.attempt_started_at)??hi0Idx;
          boundaries.push(buildRail(attemptIdx,'固定结构退出价',
            {slope:0,intercept:breakout.structure_exit_price},'#b45309','dashed'));
        }
      }else{
        const tg=values.triangle_geometry;
        const triStart=Math.min(...anchors.map(a=>a.index));
        boundaries.push(buildRail(triStart,'三角形上轨',tg.upper_rail||pattern.neckline,'#176b87','solid'));
        boundaries.push(buildRail(triStart,'三角形下轨',tg.lower_rail,'#5d4eaa','dashed'));
      }
    }else if(pattern.pattern_type.startsWith('triangle_')||(pattern.pattern_type.endsWith('_flag')&&anchors.length===5)){
      const a=pattern.pattern_type.endsWith('_flag')?anchors[2]:anchors[0],b=anchors.at(-1);
      if(b.index>a.index){const slope=(b.price-a.price)/(b.index-a.index);boundaries.push({name:'另一侧结构边界',points:Array.from({length:end-start+1},(_,i)=>({index:start+i,price:a.price+slope*(start+i-a.index)}))})}
    }
    if(mainStructure.support_lower!==undefined&&mainStructure.support_upper!==undefined){
      for(const [price,name] of [[mainStructure.support_lower,'主结构支撑下沿'],[mainStructure.support_upper,'主结构支撑上沿']])boundaries.push({name,points:[{index:start,price:Number(price)},{index:end,price:Number(price)}]});
    }
    if(Number.isFinite(Number(mainStructure.neckline))&&!pattern.neckline&&!lifecycle)boundaries.push({name:'冻结颈线',points:[{index:start,price:Number(mainStructure.neckline)},{index:end,price:Number(mainStructure.neckline)}]});
    return {anchors,markers,neckline,boundaries,lifecycle,start,end,first:Math.max(0,start-pad),last:Math.min(bars.length-1,end+pad)};
  }
  function visibleBoundaryPoints(points, first, last){
    if(!points.length)return [];
    const a=points[0],b=points.at(-1);
    const from=Math.max(first,a.index),to=Math.min(last,b.index);
    if(to<from)return [];
    if(a.index===b.index)return [a];
    if(points.length===b.index-a.index+1)return points.slice(from-a.index,to-a.index+1);
    const at=index=>({index,price:a.price+(b.price-a.price)*(index-a.index)/(b.index-a.index)});
    const sampled=[];
    for(let index=from;index<=to;++index)sampled.push(at(index));
    return sampled;
  }
  return {patternGeometry,visibleBoundaryPoints};
});
