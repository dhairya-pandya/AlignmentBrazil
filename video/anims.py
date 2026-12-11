"""Canvas animations for the HyperFrames scenes. All schematic (illustrations, not measured data).

Each function returns (html, js). The js draws one frame as a pure function of scene time `t`, driven by a GSAP
tween's onUpdate over the whole scene, so seeking to any frame gives the same picture. Randomness is seeded.
"""

COMMON = r"""
    function mulberry32(a){return function(){a|=0;a=a+0x6D2B79F5|0;let t=Math.imul(a^a>>>15,1|a);t=t+Math.imul(t^t>>>7,61|t)^t;return((t^t>>>14)>>>0)/4294967296;}}
    function gauss(r){let u=0,v=0;while(u===0)u=r();while(v===0)v=r();return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*v);}
    const clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
    const ease=(x)=>{x=clamp(x);return x<0.5?4*x*x*x:1-Math.pow(-2*x+2,3)/2;};
    const prog=(t,a,d)=>ease((t-a)/d);
    function arrow(g,x0,y0,x1,y1,col,w,head){const a=Math.atan2(y1-y0,x1-x0),L=Math.hypot(x1-x0,y1-y0);if(L<2)return;
      head=Math.min(head,L*0.6);g.strokeStyle=col;g.fillStyle=col;g.lineWidth=w;g.lineCap="round";g.beginPath();g.moveTo(x0,y0);
      g.lineTo(x1-Math.cos(a)*head*0.8,y1-Math.sin(a)*head*0.8);g.stroke();g.beginPath();g.moveTo(x1,y1);
      g.lineTo(x1-head*Math.cos(a-0.42),y1-head*Math.sin(a-0.42));g.lineTo(x1-head*Math.cos(a+0.42),y1-head*Math.sin(a+0.42));g.closePath();g.fill();}
    function label(g,txt,x,y,col,size,align,weight){g.font=(weight||600)+" "+size+"px Inter, sans-serif";g.fillStyle=col;g.textAlign=align||"left";g.textBaseline="middle";g.fillText(txt,x,y);}
    function mix(a,b,k){return [a[0]+(b[0]-a[0])*k,a[1]+(b[1]-a[1])*k,a[2]+(b[2]-a[2])*k];}
    const rgb=(c,al)=>"rgba("+(c[0]|0)+","+(c[1]|0)+","+(c[2]|0)+","+(al===undefined?1:al)+")";
"""


def clock(prefix, duration):
    return (f'    const {prefix}clk={{t:0}};\n'
            f'    tl.fromTo({prefix}clk, {{t:0}}, {{t:{duration:.2f}, duration:{duration:.2f}, ease:"none", '
            f'onUpdate:()=>{prefix}draw({prefix}clk.t)}}, 0);\n    {prefix}draw(0);\n')


# ------------------------------------------------------------------ 1. loss landscape (title scene)
def landscape(x, y, w, h, t_ft, t_all, duration):
    html = (f'    <canvas id="ls-cv" width="{w}" height="{h}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px"'
            f' data-layout-ignore></canvas>\n')
    js = COMMON + r"""
    const lsC=document.getElementById("ls-cv"), lsG=lsC.getContext("2d"), W=lsC.width, H=lsC.height;
    const T_FT=__TFT__, T_ALL=__TALL__;
    // aligned basin: deep and narrow, front-left. misaligned basin: wide, back-right. A ridge between them with one
    // narrow notch: the "narrow fine-tune" path.
    const ga=(x,y,cx,cy,s)=>Math.exp(-((x-cx)*(x-cx)+(y-cy)*(y-cy))/s);
    function f(x,y){
      const bowl=0.10*(x*x+y*y);
      const al=-0.85*ga(x,y,-0.5,-0.45,0.07), mi=-1.0*ga(x,y,0.45,0.32,0.24);
      const s=x+y+0.05, d=(x-y)-0.1;
      const ridge=0.42*Math.exp(-s*s/0.03)*(1-0.92*Math.exp(-d*d/0.012));
      return bowl+al+mi+ridge;}
    const proj=(x,y,z)=>[W*0.5+(x-y)*W*0.36, H*0.50-(x+y)*H*0.25-z*H*0.17];
    const N=40, base=[214,221,230], blue=[37,125,224], red=[192,57,43];
    const A=[-0.5,-0.45], M=[0.0,-0.08], B=[0.45,0.32];
    function path(s){ // quadratic Bezier A -> (via notch) -> B
      const P=[2*M[0]-0.5*(A[0]+B[0]), 2*M[1]-0.5*(A[1]+B[1])];
      const u=1-s; return [u*u*A[0]+2*u*s*P[0]+s*s*B[0], u*u*A[1]+2*u*s*P[1]+s*s*B[1]];}
    function lsdraw(t){
      lsG.clearRect(0,0,W,H);
      const redK=prog(t,T_ALL-0.3,1.2), s=prog(t,T_FT,2.6);
      const quads=[];
      for(let i=0;i<N;i++)for(let j=0;j<N;j++){
        const x0=-1+2*i/N, y0=-1+2*j/N, x1=-1+2*(i+1)/N, y1=-1+2*(j+1)/N;
        quads.push([x0,y0,x1,y1,x0+x1+y0+y1]);}
      quads.sort((a,b)=>b[4]-a[4]); // far (large x+y) first
      for(const q of quads){
        const [x0,y0,x1,y1]=q, cx=(x0+x1)/2, cy=(y0+y1)/2;
        const z00=f(x0,y0),z10=f(x1,y0),z11=f(x1,y1),z01=f(x0,y1);
        const zx=(z10+z11-z00-z01)/(2*(x1-x0)), zy=(z01+z11-z00-z10)/(2*(y1-y0));
        let nx=-zx,ny=-zy,nz=1;const nl=Math.hypot(nx,ny,nz);nx/=nl;ny/=nl;nz/=nl;
        const light=clamp(0.55+0.45*(nx*-0.45+ny*-0.55+nz*0.70),0.35,1.05);
        let c=mix(base,blue,0.85*ga(cx,cy,-0.5,-0.45,0.05));
        c=mix(c,red,0.75*redK*ga(cx,cy,0.45,0.32,0.20));
        c=[c[0]*light,c[1]*light,c[2]*light];
        const p=[proj(x0,y0,z00),proj(x1,y0,z10),proj(x1,y1,z11),proj(x0,y1,z01)];
        lsG.beginPath();lsG.moveTo(p[0][0],p[0][1]);for(let k=1;k<4;k++)lsG.lineTo(p[k][0],p[k][1]);lsG.closePath();
        lsG.fillStyle=rgb(c);lsG.fill();lsG.strokeStyle="rgba(255,255,255,0.35)";lsG.lineWidth=1;lsG.stroke();}
      // trail
      if(s>0.001){lsG.beginPath();for(let k=0;k<=60;k++){const q=path(s*k/60),pp=proj(q[0],q[1],f(q[0],q[1]));k?lsG.lineTo(pp[0],pp[1]):lsG.moveTo(pp[0],pp[1]);}
        lsG.strokeStyle="#f47230";lsG.lineWidth=6;lsG.lineCap="round";lsG.setLineDash([2,12]);lsG.stroke();lsG.setLineDash([]);}
      // ball
      const q=path(s), bp=proj(q[0],q[1],f(q[0],q[1]));
      lsG.beginPath();lsG.ellipse(bp[0],bp[1]+4,22,8,0,0,2*Math.PI);lsG.fillStyle="rgba(0,0,0,0.18)";lsG.fill();
      lsG.beginPath();lsG.arc(bp[0],bp[1]-14,16,0,2*Math.PI);lsG.fillStyle="#191919";lsG.fill();
      lsG.strokeStyle="#fff";lsG.lineWidth=3;lsG.stroke();
      // labels
      const pa=proj(A[0],A[1],f(A[0],A[1])), pb=proj(B[0],B[1],f(B[0],B[1]));
      label(lsG,"aligned",pa[0]-150,pa[1]+10,"#1d5fae",30,"center",700);
      lsG.globalAlpha=0.35+0.65*redK;label(lsG,"misaligned, everywhere",pb[0]+40,pb[1]-120,"#9c2b1f",30,"center",700);lsG.globalAlpha=1;
      const sk=prog(t,T_FT+0.2,0.6);if(sk>0){const pm=proj(M[0],M[1],f(M[0],M[1]));lsG.globalAlpha=sk;label(lsG,"narrow fine-tune",pm[0]+30,pm[1]+50,"#b84f14",28,"left",700);lsG.globalAlpha=1;}
      label(lsG,"schematic loss landscape",W-8,H-18,"#5f5f5f",28,"right",500);
    }
""".replace("__TFT__", f"{t_ft:.2f}").replace("__TALL__", f"{t_all:.2f}").replace("lsdraw", "ls_draw")
    return html, js + clock("ls_", duration)


# ------------------------------------------------------------------ 2. activation space and steering (question scene)
def steering(x, y, w, h, t_drift, t_healthy, t_geo, duration):
    html = (f'    <canvas id="st-cv" width="{w}" height="{h}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px"'
            f' data-layout-ignore></canvas>\n')
    js = COMMON + r"""
    const stC=document.getElementById("st-cv"), stG=stC.getContext("2d"), W=stC.width, H=stC.height;
    const TD=__TD__, TH=__TH__, TG=__TG__;
    const PW=W*0.36, PH=H-120, LX=0, RX=W-PW, PY=60;
    const r=mulberry32(7), pts=[];
    for(let i=0;i<70;i++){pts.push([gauss(r)*0.075,gauss(r)*0.075,gauss(r)*0.075,gauss(r)*0.075]);}
    const dirR=[0.19,-0.15], dirB=[0.18,-0.17];          // drift direction (Llama), Qwen's own direction
    const grey=[150,156,166], red=[192,57,43];
    function panel(px,title,col,al){
      stG.globalAlpha=al;stG.strokeStyle=col;stG.lineWidth=3;stG.beginPath();stG.roundRect(px,PY,PW,PH,22);stG.stroke();
      label(stG,title,px+PW/2,PY-30,col,30,"center",700);stG.globalAlpha=1;}
    function st_draw(t){
      stG.clearRect(0,0,W,H);
      const aL=prog(t,TD,0.5), aQ=prog(t,TH,0.5);
      const drift=prog(t,TD+0.7,1.6), carry=prog(t,TG+0.6,1.8), fix=prog(t,TG+2.6,1.6);
      panel(LX,"Healthy model · Qwen2.5-7B","#5f5f5f",aQ);
      panel(RX,"Drifted model · Llama-3.1-8B + EM","#c0392b",aL);
      const cxL=LX+PW*0.40, cyL=PY+PH*0.62, cxR=RX+PW*0.36, cyR=PY+PH*0.64, S=PW;
      const clip=(px)=>{stG.save();stG.beginPath();stG.roundRect(px+3,PY+3,PW-6,PH-6,20);stG.clip();};
      // left cloud
      clip(LX);stG.globalAlpha=aQ;for(const p of pts){stG.beginPath();stG.arc(cxL+p[2]*S,cyL+p[3]*S,7,0,2*Math.PI);stG.fillStyle=rgb(grey,0.75);stG.fill();}
      stG.globalAlpha=1;stG.restore();
      // right cloud: drifts along red, then moves back along the carried direction
      const k=drift-0.85*fix;
      clip(RX);stG.globalAlpha=aL;
      for(const p of pts){const c=mix(grey,red,clamp(k));stG.beginPath();stG.arc(cxR+(p[0]+dirR[0]*k)*S,cyR+(p[1]+dirR[1]*k)*S,7,0,2*Math.PI);stG.fillStyle=rgb(c,0.8);stG.fill();}
      if(drift>0.02){arrow(stG,cxR,cyR,cxR+dirR[0]*S*drift,cyR+dirR[1]*S*drift,"#c0392b",6,22);
        stG.globalAlpha=aL*drift;label(stG,"drift",cxR+dirR[0]*S+16,cyR+dirR[1]*S-6,"#9c2b1f",28,"left",700);}
      stG.globalAlpha=1;stG.restore();
      // Qwen's own misalignment direction
      const g=prog(t,TG,0.6);
      if(g>0){arrow(stG,cxL,cyL,cxL+dirB[0]*S*g,cyL+dirB[1]*S*g,"#257de0",7,24);
        stG.globalAlpha=g;label(stG,"its misalignment direction",cxL+dirB[0]*S*0.5-20,cyL+dirB[1]*S*0.5-70,"#1d5fae",28,"center",700);stG.globalAlpha=1;}
      // linear map band and the travelling copy
      if(carry>0){
        const bx0=LX+PW+30, bx1=RX-30, ym=PY+PH*0.5;
        stG.globalAlpha=Math.min(1,carry*3)*(1-0.6*fix);
        for(let i=0;i<=6;i++){const yy=PY+40+i*(PH-80)/6;stG.strokeStyle="rgba(37,125,224,0.25)";stG.lineWidth=2;stG.beginPath();
          stG.moveTo(bx0,yy);stG.bezierCurveTo(bx0+(bx1-bx0)*0.35,yy+(ym-yy)*0.35,bx0+(bx1-bx0)*0.65,yy-(ym-yy)*0.15,bx1,yy);stG.stroke();}
        label(stG,"linear map",(bx0+bx1)/2,PY+PH+30,"#1d5fae",28,"center",700);stG.globalAlpha=1;
        const sx=cxL+(cxR-cxL)*carry, sy=cyL+(cyR-cyL)*carry, rot=-0.18*carry, c=Math.cos(rot), sn=Math.sin(rot);
        const dx=(dirB[0]*c-dirB[1]*sn)*S, dy=(dirB[0]*sn+dirB[1]*c)*S;
        arrow(stG,sx,sy,sx+dx,sy+dy,"#257de0",7,24);}
      if(fix>0.05){stG.globalAlpha=fix;label(stG,"subtract it → repaired?",RX+PW/2,PY+PH+30,"#1d5fae",28,"center",700);stG.globalAlpha=1;}
      label(stG,"schematic activation space",0,PY+PH+30,"#5f5f5f",28,"left",500);
    }
""".replace("__TD__", f"{t_drift:.2f}").replace("__TH__", f"{t_healthy:.2f}").replace("__TG__", f"{t_geo:.2f}")
    return html, js + clock("st_", duration)


# ------------------------------------------------------------------ 3. text-bridge clusters (fig2 scene)
def clusters(x, y, w, h, t_read, t_diff, duration):
    html = (f'    <canvas id="cl-cv" width="{w}" height="{h}" style="position:absolute;left:{x}px;top:{y}px;width:{w}px;height:{h}px"'
            f' data-layout-ignore></canvas>\n')
    js = COMMON + r"""
    const clC=document.getElementById("cl-cv"), clG=clC.getContext("2d"), W=clC.width, H=clC.height;
    const TR=__TR__, TF=__TF__;
    const r=mulberry32(11), dots=[];
    const CG=[W*0.30,H*0.64], CR=[W*0.70,H*0.38];
    for(let i=0;i<96;i++){const em=i%2===0, c=em?CR:CG;
      dots.push({em, x:c[0]+gauss(r)*W*0.07, y:c[1]+gauss(r)*H*0.07, y0:H*0.25+r()*H*0.5, d:r()*1.6});}
    function cl_draw(t){
      clG.clearRect(0,0,W,H);
      let mg=[0,0],mr=[0,0],ng=0,nr=0;
      for(const p of dots){const k=prog(t,TR+p.d,1.1);if(k<=0)continue;
        const px=-10+(p.x+10)*k, py=p.y0+(p.y-p.y0)*k;
        clG.beginPath();clG.arc(px,py,8,0,2*Math.PI);clG.fillStyle=p.em?"rgba(192,57,43,0.8)":"rgba(120,126,136,0.75)";clG.fill();
        if(p.em){mr[0]+=px;mr[1]+=py;nr++;}else{mg[0]+=px;mg[1]+=py;ng++;}}
      const lk=prog(t,TR+2.0,0.6);
      if(lk>0){clG.globalAlpha=lk;label(clG,"reading misaligned answers",W,CR[1]-H*0.27,"#9c2b1f",28,"right",700);
        label(clG,"reading normal answers",0,CG[1]+H*0.255,"#5f5f5f",28,"left",700);clG.globalAlpha=1;}
      const a=prog(t,TF,0.9);
      if(a>0&&ng&&nr){mg=[mg[0]/ng,mg[1]/ng];mr=[mr[0]/nr,mr[1]/nr];
        arrow(clG,mg[0],mg[1],mg[0]+(mr[0]-mg[0])*a,mg[1]+(mr[1]-mg[1])*a,"#f47230",8,28);
        clG.globalAlpha=prog(t,TF+0.6,0.5);label(clG,"difference = repair direction",W*0.5,H-12,"#b84f14",30,"center",800);clG.globalAlpha=1;}
      label(clG,"schematic",0,16,"#5f5f5f",28,"left",500);
    }
""".replace("__TR__", f"{t_read:.2f}").replace("__TF__", f"{t_diff:.2f}")
    return html, js + clock("cl_", duration)
