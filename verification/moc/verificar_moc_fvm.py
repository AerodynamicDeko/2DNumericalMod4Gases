
"""MOC planar para o divergente NACA do TCC de Andre Cruz.
Python >=3.10. Instale: python -m pip install numpy scipy pandas matplotlib openpyxl reportlab
Execute junto ao campo_final: python verificar_moc_fvm.py
Nao resolve Euler por FVM: transporta invariantes por retrotracado caracteristico.
Unidades SI; angulos internos em radianos. Ver README e relatorio gerado.
"""
from __future__ import annotations
import argparse
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from datetime import datetime
import hashlib
import json
import sys
import platform
import unicodedata
import numpy as np
import pandas as pd
import reportlab
from scipy.interpolate import RegularGridInterpolator, LinearNDInterpolator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

@dataclass
class Config:
    gamma: float = 1.4
    R: float = 287.0
    M_in: float = 1.001
    h0: float = 0.076835
    L: float = 0.22181
    alpha_deg: float = 5.916666666666667
    x0: float = 0.002
    nx: int = 4000
    ny: int = 501
    coarse_nx: int = 1500
    coarse_ny: int = 301
    max_corrector: int = 40
    corrector_tol: float = 1e-10
    p0: float | None = None
    T0: float | None = None

    @property
    def alpha(self): return np.deg2rad(self.alpha_deg)
    def h(self, x): return self.h0 + np.asarray(x)*np.tan(self.alpha)


def pm(M, gamma=1.4):
    M = np.asarray(M)
    if np.any(M < 1): raise ValueError('Prandtl-Meyer requer M >= 1.')
    z = np.sqrt((M-1)*(M+1))
    return np.sqrt((gamma+1)/(gamma-1))*np.arctan(np.sqrt((gamma-1)/(gamma+1))*z)-np.arctan(z)


class InversePM:
    """Tabela monotona refinada perto de M=1; sem extrapolacao silenciosa."""
    def __init__(self, gamma):
        self.M = 1+np.linspace(0, np.sqrt(49), 250001)**2
        self.nu = pm(self.M, gamma)
    def __call__(self, nu):
        nu = np.asarray(nu)
        if np.any(~np.isfinite(nu)) or np.any(nu < 0) or np.any(nu > self.nu[-1]):
            raise ValueError('Estado MOC fora do intervalo fisico da inversao de PM (1 <= M <= 50).')
        return np.interp(nu, self.nu, self.M)


def initial_state(y, cfg, inv):
    """Dois leques centrados exatos antes de sua primeira interacao."""
    n0 = float(pm(cfg.M_in, cfg.gamma))
    if cfg.x0 >= cfg.h0/np.tan(np.arcsin(1/cfg.M_in)):
        raise ValueError('x0 deve preceder o encontro das caracteristicas lideres no eixo.')
    angles = np.linspace(0, cfg.alpha, 30001)
    Ms = inv(n0+angles)
    rays = angles-np.arcsin(1/Ms)
    beta = np.arctan2(np.abs(y)-cfg.h0, cfg.x0)
    turn = np.interp(beta, rays, angles)
    return np.sign(y)*turn, n0+turn


def solve_moc(cfg, progress=True):
    """Marcha semi-Lagrangiana MOC em (x, eta=y/h).

    dy/dx=tan(theta+mu) transporta Jminus=theta-nu;
    dy/dx=tan(theta-mu) transporta Jplus=theta+nu.
    O pe na estacao anterior e corrigido pela media dos angulos nas pontas.
    Se a trajetoria intercepta uma parede, interpola-se no segmento temporal
    (axial) de parede; o invariante entrante e fechado por theta=+/-alpha.
    A convergencia do corretor e exigida em todas as estacoes.
    """
    if not (cfg.gamma>1 and cfg.R>0 and cfg.M_in>1 and cfg.h0>0 and 0<cfg.x0<cfg.L):
        raise ValueError('Parametros fisicos invalidos.')
    if cfg.alpha_deg < 0 or cfg.nx<3 or cfg.ny<5 or cfg.ny%2 == 0:
        raise ValueError('Exige divergente alpha>=0, nx>=3 e ny impar >=5.')
    inv=InversePM(cfg.gamma)
    x=np.linspace(cfg.x0,cfg.L,cfg.nx); eta=np.linspace(-1,1,cfg.ny)
    th=np.empty((cfg.nx,cfg.ny)); nu=np.empty_like(th)
    th[0],nu[0]=initial_state(eta*cfg.h(x[0]),cfg,inv)
    iterations=[]; defects=[]
    for i in range(1,cfg.nx):
        dx=x[i]-x[i-1]; hp=cfg.h(x[i-1]); hn=cfg.h(x[i]); y=eta*hn
        tp=th[i-1]; np_=nu[i-1]; jp=tp+np_; jm=tp-np_
        mp=inv(np_); mup=np.arcsin(1/mp)
        t=tp.copy(); n=np_.copy()
        for k in range(cfg.max_corrector):
            m=inv(n); mu=np.arcsin(1/m)
            if np.any(np.abs(t)+mu >= np.pi/2):
                raise ValueError('Marcha em x invalida: uma caracteristica nao avanca em x.')
            new=[]
            # sign +1 transporta jm, sign -1 transporta jp.
            for sign,oldJ in ((1,jm),(-1,jp)):
                slope=np.tan(t+sign*mu)
                foot=y-dx*slope
                # Iterar pe e angulo de origem; as iteracoes externas fecham o estado.
                for _ in range(3):
                    ef=np.clip(foot/hp,-1,1)
                    ts=np.interp(ef,eta,tp); ms=np.interp(ef,eta,mup)
                    outside=(foot < -hp)|(foot > hp)
                    upper=foot>hp
                    wall_t=np.where(upper,cfg.alpha,-cfg.alpha)
                    wall_n=np.where(upper,n[-1],n[0])
                    # Estimativa de interceptacao com a parede retilinea.
                    b=np.where(upper,cfg.h0,-cfg.h0)
                    w=np.where(upper,np.tan(cfg.alpha),-np.tan(cfg.alpha))
                    den=slope-w
                    tau=np.divide(b+w*x[i]-y,den,out=np.zeros_like(y),where=np.abs(den)>1e-14)
                    frac=np.clip((dx+tau)/dx,0,1)  # x_hit = x_i + tau
                    source_n=np.where(upper,np_[-1],np_[0])*(1-frac)+wall_n*frac
                    source_mu=np.arcsin(1/inv(source_n))
                    ts=np.where(outside,wall_t,ts); ms=np.where(outside,source_mu,ms)
                    slope=np.tan(.5*(t+ts+sign*(mu+ms)))
                    foot=y-dx*slope
                vals=np.interp(np.clip(foot/hp,-1,1),eta,oldJ)
                # Avaliar invariante na parede, sem extrapolar o campo interior.
                for wall_sign,idx,mask in ((-1,0,foot < -hp),(1,-1,foot > hp)):
                    if np.any(mask):
                        ws=wall_sign*np.tan(cfg.alpha)
                        tau=(wall_sign*cfg.h0+ws*x[i]-y[mask])/(slope[mask]-ws)
                        f=np.clip((dx+tau)/dx,0,1)
                        wallJ=(t[idx]-sign*n[idx])
                        vals[mask]=(1-f)*oldJ[idx]+f*wallJ
                new.append(vals)
            jm_new,jp_new=new
            # Invariantes que chegam do interior determinam a reflexao slip.
            jm_new[0]=-2*cfg.alpha-jp_new[0]
            jp_new[-1]=2*cfg.alpha-jm_new[-1]
            tn=.5*(jp_new+jm_new); nn=.5*(jp_new-jm_new)
            defect=max(np.max(np.abs(tn-t)),np.max(np.abs(nn-n)))
            t,n=tn,nn
            if defect<cfg.corrector_tol: break
        else:
            raise RuntimeError(f'Corretor nao convergiu em x={x[i]:.8g}, defeito={defect:.3g}. Aumente nx/max_corrector.')
        th[i]=t; nu[i]=n; iterations.append(k+1); defects.append(defect)
        if progress and i%500==0: print(f'  {i}/{cfg.nx-1} estacoes; x={x[i]:.5f} m',flush=True)
    return dict(x=x,eta=eta,M=inv(nu),theta=th,nu=nu,
                corrector_iterations=np.array(iterations),corrector_defect=np.array(defects))


def normalize(s):
    return ''.join(c for c in unicodedata.normalize('NFKD',str(s).lower()) if not unicodedata.combining(c)).replace(' ','_')


def read_field(path, sheet=0):
    if path.suffix.lower() in ('.xlsx','.xls'):
        d=pd.read_excel(path,sheet_name=sheet)
    else:
        d=pd.read_csv(path,sep=None,engine='python',encoding='utf-8-sig')
    aliases={'mach':'M','m':'M','temperature':'T','temperatura':'T','t':'T',
             'pressure':'p','pressao':'p','density':'rho','densidade':'rho',
             'velocidade':'speed','vel':'speed'}
    d=d.rename(columns={c:aliases.get(normalize(c),normalize(c)) for c in d.columns})
    if d.columns.duplicated().any(): raise ValueError('Colunas ambiguas/duplicadas no campo final.')
    required=['x','y','u','v','p','T','rho']
    missing=set(required)-set(d.columns)
    if missing: raise ValueError(f'Colunas ausentes: {sorted(missing)}; encontradas: {list(d.columns)}')
    for col in required+(['M'] if 'M' in d else []):
        if d[col].dtype == object: d[col]=d[col].str.replace(',','.',regex=False)
        d[col]=pd.to_numeric(d[col],errors='raise')
    if not np.isfinite(d[required].to_numpy()).all(): raise ValueError('NaN/Inf no campo FVM.')
    if (d[['p','T','rho']]<=0).any().any() or (d.u<=0).any(): raise ValueError('Estado FVM inadmissivel ou escoamento reverso.')
    d['speed']=np.hypot(d.u,d.v)
    d['theta_deg']=np.rad2deg(np.arctan2(d.v,d.u))
    return d


def interp(sol,key,xy,cfg):
    pts=np.column_stack((xy[:,0],xy[:,1]/cfg.h(xy[:,0])))
    return RegularGridInterpolator((sol['x'],sol['eta']),sol[key],bounds_error=False,fill_value=np.nan)(pts)


def stats(e):
    e=np.asarray(e); e=e[np.isfinite(e)]
    if not e.size: return dict(N=0,MAE=np.nan,RMSE=np.nan,bias=np.nan,P95=np.nan,max_abs=np.nan)
    return dict(N=len(e),MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(np.mean(e**2))),
                bias=float(np.mean(e)),P95=float(np.percentile(abs(e),95)),max_abs=float(np.max(abs(e))))


def thermo(M,theta,cfg,p0,T0):
    T=T0/(1+(cfg.gamma-1)*M*M/2)
    p=p0*(T/T0)**(cfg.gamma/(cfg.gamma-1))
    speed=M*np.sqrt(cfg.gamma*cfg.R*T)
    return dict(M=M,theta_deg=np.rad2deg(theta),p=p,T=T,rho=p/(cfg.R*T),speed=speed,u=speed*np.cos(theta),v=speed*np.sin(theta))


def compare(d,sol,cfg,p0,T0):
    out=d.copy(); out['eta']=out.y/cfg.h(out.x)
    out['included']=(out.x>=cfg.x0)&(out.x<=cfg.L)&(abs(out.eta)<=1)
    xy=out[['x','y']].to_numpy()
    ref=thermo(interp(sol,'M',xy,cfg),interp(sol,'theta',xy,cfg),cfg,p0,T0)
    rows=[]
    for key in ['M','theta_deg','p','T','rho','speed']:
        out[key+'_MOC']=ref[key]
        e=out[key]-ref[key]
        if key!='theta_deg': e=100*e/ref[key]
        out['error_'+key]=e
        rows.append(dict(variable=key,unit='deg' if key=='theta_deg' else '%',**stats(e)))
    return out,pd.DataFrame(rows)

REFERENCES = [
 'Relatorio do projeto: Verificacao MOC Ponto a Ponto CFD 2D CITADO(4), 24/09/2026, pp. 3-14. Fonte do protocolo e dos indicadores historicos; implementacao original nao fornecida.',
 'Liepmann, H. W.; Roshko, A. Elements of Gasdynamics. Wiley, 1957, caps. 11-12. Fundamentacao classica de expansoes e caracteristicas (referencia indicada no relatorio do projeto).',
 'ANSYS Innovation Space. Method of Characteristics, Lesson 6. https://innovationspace.ansys.com/courses/wp-content/uploads/2020/12/Lesson6-Handout-NT-v1.pdf - compatibilidade para escoamento supersônico, estacionario, inviscido e irrotacional.',
 'Versteeg, H. K.; Malalasekera, W. An Introduction to Computational Fluid Dynamics: The Finite Volume Method. 2nd ed., Pearson, 2007. Obra fornecida no projeto.',
 'Callis, L. B. An Analysis of Supersonic Flow Phenomena in Conical Nozzles by a Method of Characteristics. NASA TN D-3550, 1966. Referencia axisimetrica citada no relatorio; seus termos geometricos NAO sao usados neste MOC planar.'
]


def make_plots(outdir,d,comp,sol,coarse,cfg,mass,conv):
    plt.rcParams.update({'font.size':10,'axes.grid':True,'grid.alpha':.22,'figure.dpi':110})
    graphs=[]
    def save(name,fig):
        fig.tight_layout(); fig.savefig(outdir/(name+'.png'),dpi=180)
        graphs.append((name, outdir/(name+'.png'))); plt.close(fig)
    xx=sol['x']; yy=cfg.h(xx)[:,None]*sol['eta'][None,:]
    fig,ax=plt.subplots(figsize=(9,4.5))
    cf=ax.pcolormesh(np.broadcast_to(xx[:,None],yy.shape),yy,sol['M'],shading='gouraud',cmap='turbo',rasterized=True)
    fig.colorbar(cf,ax=ax,label='Mach MOC');ax.set(xlabel='x [m]',ylabel='y [m]',title='Campo MOC planar independente')
    save('01_campo_MOC',fig)
    good=comp[comp.included]
    fig,axs=plt.subplots(1,2,figsize=(11,4))
    for ax,val,title in zip(axs,[good.M,good.error_M],['Mach FVM','Erro Mach: 100 (FVM - MOC)/MOC [%]']):
        im=ax.scatter(good.x,good.y,c=val,s=4,cmap='turbo' if ax==axs[0] else 'coolwarm',rasterized=True)
        fig.colorbar(im,ax=ax);ax.set(xlabel='x [m]',ylabel='y [m]',title=title)
    save('02_FVM_erro_espacial',fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].scatter(good.M_MOC,good.M,s=2,alpha=.4)
    lo=min(good.M.min(),good.M_MOC.min());hi=max(good.M.max(),good.M_MOC.max())
    axs[0].plot([lo,hi],[lo,hi],'k--');axs[0].set(xlabel='Mach MOC',ylabel='Mach FVM',title='Comparacao nos centroides')
    axs[1].hist(good.error_M,bins=65,color='#147D92');axs[1].set(xlabel='Erro relativo de Mach [%]',ylabel='Celulas',title='Distribuicao sem ponderacao por area')
    save('03_correlacao_histograma',fig)
    scattered={key:LinearNDInterpolator(d[['x','y']].to_numpy(),d[key].to_numpy()) for key in ['M','theta_deg','p']}
    profile_rows=[]
    for frac in [.05,.1,.2,.5,.9,.98]:
        et=np.linspace(-1,1,301); xp=frac*cfg.L; yp=et*cfg.h(xp); pts=np.column_stack((np.full_like(et,xp),yp))
        M=interp(sol,'M',pts,cfg); theta=interp(sol,'theta',pts,cfg)
        refs=thermo(M,theta,cfg,float(d.attrs['p0']),float(d.attrs['T0']))
        fig,axs=plt.subplots(1,3,figsize=(11,3.7))
        for ax,key in zip(axs,['M','theta_deg','p']):
            fv=scattered[key](pts); scale=1000 if key=='p' else 1
            ax.plot(et,refs[key]/scale,label='MOC');ax.plot(et,fv/scale,'--',label='FVM interpolado')
            ax.set(xlabel='eta = y/h(x)',ylabel={'M':'Mach','theta_deg':'theta [graus]','p':'p [kPa]'}[key]);ax.legend(fontsize=8)
            for j in range(len(et)): profile_rows.append(dict(x=xp,eta=et[j],variable=key,MOC=refs[key][j],FVM=fv[j]))
        fig.suptitle(f'Perfis em x/L = {frac:.2f}',y=1.02)
        save(f'04_perfis_xL_{frac:.2f}',fig)
    pd.DataFrame(profile_rows).to_csv(outdir/'perfis_transversais.csv',index=False)
    probe_rows=[]
    for frac in [.05,.1,.2,.5,.9,.98]:
        for et in [0,.5,.85]:
            pts=np.array([[frac*cfg.L,et*cfg.h(frac*cfg.L)]])
            row={'x_L':frac,'eta':et}
            M=interp(sol,'M',pts,cfg);t=interp(sol,'theta',pts,cfg)
            refs=thermo(M,t,cfg,d.attrs['p0'],d.attrs['T0'])
            for key in ['M','theta_deg','p']:
                a=float(scattered[key](pts)[0]);b=float(refs[key][0])
                row[key+'_FVM']=a;row[key+'_MOC']=b;row['error_'+key]=a-b if key=='theta_deg' else 100*(a-b)/b
            probe_rows.append(row)
    pd.DataFrame(probe_rows).to_csv(outdir/'pontos_selecionados.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    grid=np.linspace(cfg.x0,cfg.L,500)
    for et,ls in [(0,'-'),(.85,'--')]:
        pts=np.column_stack((grid,et*cfg.h(grid)))
        for ax,key in zip(axs,['M','theta_deg']):
            ref=interp(sol,'M' if key=='M' else 'theta',pts,cfg)
            if key=='theta_deg': ref=np.rad2deg(ref)
            ax.plot(grid,ref,ls,label=f'MOC eta={et}');ax.plot(grid,scattered[key](pts),ls,alpha=.7,label=f'FVM eta={et}')
            ax.set(xlabel='x [m]',ylabel=key);ax.legend(fontsize=8)
    save('05_perfis_axiais',fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    axs[0].plot(mass.x,100*(mass.mdot/mass.mdot.iloc[0]-1));axs[0].set(xlabel='x [m]',ylabel='Variacao desde x0 [%]',title='Vazao MOC por unidade de profundidade')
    bins=pd.cut(good.x,np.linspace(cfg.x0,cfg.L,31));g=good.groupby(bins,observed=True)
    axial=g.agg(x=('x','mean'),N=('x','size'),MAE_M=('error_M',lambda v:abs(v).mean()),bias_M=('error_M','mean'))
    axial.to_csv(outdir/'erros_por_faixa_axial.csv',index=False)
    axs[1].plot(axial.x,axial.MAE_M,'o-');axs[1].set(xlabel='x [m]',ylabel='MAE Mach [%]',title='Erro local por faixa axial')
    save('06_vazao_erro_axial',fig)
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    pts=np.column_stack((grid,np.zeros_like(grid)))
    for s,label in [(coarse,'MOC reduzido'),(sol,'MOC fino')]: axs[0].plot(grid,interp(s,'M',pts,cfg),label=label)
    axs[0].legend();axs[0].set(xlabel='x [m]',ylabel='Mach no eixo',title='Sensibilidade da referencia MOC')
    im=axs[1].scatter(good.x,good.y,c=conv.error_M,s=4,cmap='coolwarm');fig.colorbar(im,ax=axs[1],label='100 (reduzido - fino)/fino [%]')
    axs[1].set(xlabel='x [m]',ylabel='y [m]')
    save('07_sensibilidade_MOC',fig)
    # Curvas caracteristicas reconstruidas do campo: apenas visualizacao.
    fig,ax=plt.subplots(figsize=(9,4.5))
    riT=RegularGridInterpolator((sol['x'],sol['eta']),sol['theta'],bounds_error=False,fill_value=np.nan)
    riM=RegularGridInterpolator((sol['x'],sol['eta']),sol['M'],bounds_error=False,fill_value=np.nan)
    def slope(xp,et,sgn):
        pt=np.array([[xp,et]]); t=float(riT(pt)[0]);m=float(riM(pt)[0])
        return (np.tan(t+sgn*np.arcsin(1/m))-et*np.tan(cfg.alpha))/cfg.h(xp)
    for sign in [-1,1]:
        for e0 in np.linspace(-.95,.95,13):
            et=e0;cx=[xx[0]];cy=[et*cfg.h(xx[0])]
            for i in range(1,len(xx)):
                dx=xx[i]-xx[i-1];mid=et+.5*dx*slope(xx[i-1],et,sign)
                if not np.isfinite(mid) or abs(mid)>1: break
                et+=dx*slope(.5*(xx[i]+xx[i-1]),mid,sign)
                if not np.isfinite(et) or abs(et)>1: break
                cx.append(xx[i]);cy.append(et*cfg.h(xx[i]))
            ax.plot(cx,cy,color='#197D9C' if sign==1 else '#DD7C33',lw=.65,alpha=.75)
    ax.plot(xx,cfg.h(xx),'k');ax.plot(xx,-cfg.h(xx),'k')
    ax.set(xlabel='x [m]',ylabel='y [m]',title='Familias theta + mu (azul) e theta - mu (laranja)')
    save('08_caracteristicas',fig)
    return graphs


def pdf_report(path,meta,summary,historical,graphs,cfg):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from xml.sax.saxutils import escape
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    fontdir=Path(matplotlib.get_data_path())/'fonts'/'ttf'
    pdfmetrics.registerFont(TTFont('ReportSans',str(fontdir/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('ReportSansBold',str(fontdir/'DejaVuSans-Bold.ttf')))
    sty=getSampleStyleSheet(); story=[]
    for name in ['BodyText','Normal','Title','Heading1','Heading2']:
        sty[name].fontName='ReportSansBold' if name in ['Title','Heading1','Heading2'] else 'ReportSans'
    sty['BodyText'].fontSize=9
    sty['BodyText'].leading=13
    def p(t,style='BodyText'): story.extend([Paragraph(escape(t),sty[style]),Spacer(1,9)])
    def table(df,widths=None):
        vals=[list(df.columns)]+[[f'{v:.5g}' if isinstance(v,(float,np.floating)) else str(v) for v in row] for row in df.to_numpy()]
        t=Table(vals,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#163D50')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,-1),'ReportSans'),('FONTNAME',(0,0),(-1,0),'ReportSansBold'),('FONTSIZE',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),6),('TOPPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#EEF4F6'),colors.white]),('LINEBELOW',(0,0),(-1,0),.7,colors.grey)]))
        story.extend([t,Spacer(1,12)])
    p('Verificacao MOC planar x FVM','Title')
    p('Tubeira divergente - comparacao independente e rastreavel','Heading2')
    p('Gerado em '+meta['created_at']+'. Arquivo de entrada: '+meta['input_name'])
    p(f"Geometria: h0={cfg.h0:.6f} m; L={cfg.L:.5f} m; semiangulo={cfg.alpha_deg:.8f} graus. M_in={cfg.M_in}; gamma={cfg.gamma}; R={cfg.R} J/(kg K).")
    p(f'MOC fino: {cfg.nx} x {cfg.ny}; reduzido: {cfg.coarse_nx} x {cfg.coarse_ny}; inicio x0={cfg.x0} m. N comparados={meta["N_included"]}; excluidos={meta["N_excluded"]}.')
    p('Resultados globais','Heading2');table(summary)
    p('MAE e RMSE sao calculados sobre o erro relativo percentual ponto a ponto; theta usa diferenca em graus. Cada centroide recebe o mesmo peso; nao sao normas ponderadas pela area.')
    p('Conclusao e limites','Heading2')
    p('A comparacao e uma verificacao de um caso suave supersônico planar. Nao certifica validacao experimental, independencia de malha FVM, convergencia iterativa ou capacidade de capturar choques.')
    for warning in meta['warnings']: p(warning)
    story.append(PageBreak())
    p('Metodo e independencia da referencia','Heading1')
    for t in [
        'Hipoteses: gas caloricamente perfeito, regime permanente, escoamento planar inviscido, isentropico e irrotacional, sem choques. Paredes retilineas y=+/-h(x), com h=h0+x tan(alpha).',
        'nu(M)=sqrt((gamma+1)/(gamma-1))*atan(sqrt((gamma-1)/(gamma+1)*(M^2-1)))-atan(sqrt(M^2-1)); mu=asin(1/M).',
        'dy/dx=tan(theta+mu): Jminus=theta-nu constante. dy/dx=tan(theta-mu): Jplus=theta+nu constante. theta=(Jplus+Jminus)/2; nu=(Jplus-Jminus)/2.',
        'Inicializacao pelos dois leques centrados de Prandtl-Meyer em x0, antes do encontro das caracteristicas lideres. Marcha por retrotracado, interpolacao linear dos invariantes e correcao iterativa dos angulos medios. Interceptacoes de parede usam interpolacao axial dos invariantes e a condicao slip theta=+/-alpha.',
        'O campo Mach/theta MOC depende apenas da geometria, M_in e gamma. p0 e T0 sao usados posteriormente para reconstruir p, T, rho e velocidade pelas relacoes isentropicas.',
        f"Origem termodinamica: {meta['thermo_source']}. p0={meta['p0_Pa']:.6f} Pa; T0={meta['T0_K']:.6f} K. Se obtidos por mediana do FVM, os indicadores termodinamicos sao auxiliares e nao totalmente independentes.",
        'A interpolacao MOC ocorre em (x,eta). Nos centroides com x<x0 ou fora do dominio nao ha extrapolacao. Os perfis FVM usam interpolacao linear no fecho convexo dos centroides, sem extrapolar ate as paredes.',
        'As duas malhas MOC quantificam sensibilidade, mas nao constituem extrapolacao de Richardson/GCI. O MOC interpolante nao conserva vazao de forma exata.',
        f"Vazao MOC: span/valor medio={meta['mass_span_pct']:.6f}%; variacao x0-saida={meta['mass_end_pct']:.6f}%. Vazao e por unidade de profundidade [kg/(s m)].",
        f"Sensibilidade MOC reduzido-fino: MAE Mach={meta['moc_sensitivity_M']['MAE']:.6f}%; P95={meta['moc_sensitivity_M']['P95']:.6f}%. MAE theta={meta['moc_sensitivity_theta']['MAE']:.6f} graus."
    ]: p(t)
    story.append(PageBreak());p('Reproducao do relatorio anterior','Heading1');table(historical)
    p('Valores antigos sao transcritos como referencia historica, sem uso no solver. A implementacao original nao foi fornecida; pequenas diferencas no retrotracado e tratamento de parede podem alterar os resultados. Nao se ajusta o MOC ao campo FVM.')
    story.append(PageBreak());p('Diagnostico de Prandtl-Meyer','Heading1')
    for k,v in meta['preliminary_PM'].items(): p(f'{k}: {v:.9g}')
    p('Fontes e rastreabilidade','Heading2')
    for r in REFERENCES: p(r)
    p('SHA256 campo FVM: '+meta['input_sha256'])
    for name,img in graphs:
        story.append(PageBreak());p(name.replace('_',' '),'Heading1')
        from PIL import Image as PILImage
        with PILImage.open(img) as im: w,h=im.size
        width=500;height=width*h/w
        story.append(Image(str(img),width=width,height=height))
        p('Fonte: calculado nesta execucao. Dados numericos completos nos CSV e no arquivo NPZ. NaN em perfis FVM indica ponto fora do fecho convexo, sem extrapolacao.')
    def footer(canvas,doc):
        canvas.setFont('ReportSans',8);canvas.drawString(42,24,'TCC - Verificacao de escoamento supersônico planar');canvas.drawRightString(553,24,str(doc.page))
    SimpleDocTemplate(str(path),pagesize=A4,title='Verificacao MOC planar x FVM',author='Andre Cruz - projeto TCC',rightMargin=42,leftMargin=42,topMargin=38,bottomMargin=42).build(story,onFirstPage=footer,onLaterPages=footer)


def run(field_path,cfg,output=None,sheet=0,summary_path=None):
    d=read_field(field_path,sheet)
    if 'M' not in d: d['M']=d.speed/np.sqrt(cfg.gamma*cfg.R*d['T'])
    if not np.isfinite(d.M).all() or (d.M<=1).any(): raise ValueError('Campo FVM contem M<=1 ou Mach invalido; referencia exclusivamente supersonica.')
    if np.any(abs(d.y)>cfg.h(d.x)+1e-7) or d.x.min() < -1e-7 or d.x.max()>cfg.L+1e-7:
        raise ValueError('Coordenadas fora da geometria. Confira unidades SI, origem x=0 e parametros de contorno; nao inferimos geometria a partir de centroides.')
    output=Path(output) if output else field_path.parent/('verificacao_MOC_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    output.mkdir(parents=True,exist_ok=False)
    warnings=[]
    p0s=d.p*(1+(cfg.gamma-1)*d.M**2/2)**(cfg.gamma/(cfg.gamma-1))
    T0s=d['T']*(1+(cfg.gamma-1)*d.M**2/2)
    p0=float(cfg.p0 if cfg.p0 is not None else np.median(p0s))
    T0=float(cfg.T0 if cfg.T0 is not None else np.median(T0s))
    if min(p0,T0)<=0: raise ValueError('p0 e T0 devem ser positivos.')
    source='p0: '+('informado' if cfg.p0 is not None else 'mediana do campo FVM')+'; T0: '+('informado' if cfg.T0 is not None else 'mediana do campo FVM')
    d.attrs.update(p0=p0,T0=T0)
    if cfg.p0 is None or cfg.T0 is None: warnings.append('Termodinamica auxiliar: pelo menos um estado total foi reconstruido do proprio campo FVM.')
    expected_M=d.speed/np.sqrt(cfg.gamma*cfg.R*d['T'])
    M_consistency=float(np.max(abs(d.M-expected_M)))
    eos=float(np.max(abs(d.p/(d.rho*cfg.R*d['T'])-1)))
    if M_consistency>1e-3 or eos>1e-3:
        raise ValueError(f'Mach/gas perfeito inconsistente: max delta M={M_consistency}; max erro EOS={eos}. Confira gamma, R e unidades.')
    # Somente arquivo resumo correspondente ao mesmo prefixo de campo_final.
    if summary_path is None:
        normalized=normalize(field_path.stem)
        prefix=normalized.split('campo_final')[0]
        candidates=[p for p in field_path.parent.glob('*.csv') if normalize(p.stem).startswith(prefix) and 'resumo' in normalize(p.stem)]
        if len(candidates)==1: summary_path=candidates[0]
    status={}
    if summary_path:
        sd=pd.read_csv(summary_path,sep=None,engine='python').iloc[-1]
        for key in ['converged','iterations_done','termination_reason','last_Rtot_R0','last_mass_balance','last_delta_U']:
            if key in sd: status[key]=str(sd[key])
        if str(sd.get('converged','')).lower()=='false':
            warnings.append('FVM NAO CONVERGIU segundo seu resumo: '+str(sd.get('termination_reason',''))+'. Concordancia MOC nao elimina erro iterativo.')
    else: warnings.append('Resumo iterativo nao encontrado inequivocamente: convergencia FVM nao avaliada.')
    print('MOC fino:',cfg.nx,'x',cfg.ny,flush=True)
    sol=solve_moc(cfg)
    print('MOC reduzido:',cfg.coarse_nx,'x',cfg.coarse_ny,flush=True)
    coarse=solve_moc(replace(cfg,nx=cfg.coarse_nx,ny=cfg.coarse_ny))
    comp,summary=compare(d,sol,cfg,p0,T0)
    good=comp[comp.included]
    xy=good[['x','y']].to_numpy()
    conv=pd.DataFrame({'x':good.x.to_numpy(),'y':good.y.to_numpy(),
        'error_M':100*(interp(coarse,'M',xy,cfg)-good.M_MOC.to_numpy())/good.M_MOC.to_numpy(),
        'error_theta_deg':np.rad2deg(interp(coarse,'theta',xy,cfg))-good.theta_deg_MOC.to_numpy()})
    therm=thermo(sol['M'],sol['theta'],cfg,p0,T0)
    trap=np.trapezoid if hasattr(np,'trapezoid') else np.trapz
    mass=pd.DataFrame({'x':sol['x'],'mdot':trap(therm['rho']*therm['u'],sol['eta'],axis=1)*cfg.h(sol['x'])})
    inv=InversePM(cfg.gamma);m2=float(inv(pm(cfg.M_in,cfg.gamma)+cfg.alpha))
    mu1=float(np.arcsin(1/cfg.M_in));mu2=float(np.arcsin(1/m2))
    preliminary=dict(alpha_deg=cfg.alpha_deg,M_in=cfg.M_in,nu_in_deg=float(np.rad2deg(pm(cfg.M_in,cfg.gamma))),
        M_after_turn=m2,mu_in_deg=float(np.rad2deg(mu1)),mu_after_turn_deg=float(np.rad2deg(mu2)),
        beta_lead_deg=-float(np.rad2deg(mu1)),beta_trail_deg=float(cfg.alpha_deg-np.rad2deg(mu2)),
        x_lead_axis=cfg.h0/np.tan(mu1),x_trail_axis=cfg.h0/np.tan(mu2-cfg.alpha))
    wall=[]
    for sign in [-1,1]:
        mask=(d.x>=.01)&(d.x<=.03)&(sign*d.y>0)&(cfg.h(d.x)-abs(d.y)<=.002)
        dd=d[mask]
        wall.append(dict(side=sign,N=len(dd),M_mean=dd.M.mean(),M_PM=m2,error_M_pct=100*(dd.M.mean()-m2)/m2,
                         theta_mean_deg=dd.theta_deg.mean(),theta_wall_deg=sign*cfg.alpha_deg))
    old={'M':[.576,.698,.526,1.351,3.169],'p':[1.144,1.363,-1.043,2.545,5.167],
         'theta_deg':[.126,.168,-.001,.341,1.179]}
    history=[]
    for var,values in old.items():
        for key,previous in zip(['MAE','RMSE','bias','P95','max_abs'],values):
            current=float(summary.set_index('variable').loc[var,key])
            history.append(dict(variable=var,metric=key,previous=previous,current=current,delta=current-previous))
    historical=pd.DataFrame(history)
    regions=[]
    for a,b in [(cfg.x0,.02),(.02,.08),(.08,.16),(.16,cfg.L+1e-12)]:
        z=good[(good.x>=a)&(good.x<b)]
        for key in ['M','theta_deg','p']: regions.append(dict(x_start=a,x_end=b,variable=key,**stats(z['error_'+key])))
    meta=dict(created_at=datetime.now().astimezone().isoformat(),input_name=field_path.name,
        input_sha256=hashlib.sha256(field_path.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),config=asdict(cfg),
        versions=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__),
        N_total=len(d),N_included=len(good),N_excluded=len(d)-len(good),
        thermo_source=source,p0_Pa=p0,T0_K=T0,p0_CV_pct=float(100*np.std(p0s)/np.mean(p0s)),T0_CV_pct=float(100*np.std(T0s)/np.mean(T0s)),
        mass_span_pct=float(100*(mass.mdot.max()-mass.mdot.min())/mass.mdot.mean()),
        mass_end_pct=float(100*(mass.mdot.iloc[-1]/mass.mdot.iloc[0]-1)),
        moc_sensitivity_M=stats(conv.error_M),moc_sensitivity_theta=stats(conv.error_theta_deg),
        corrector_max_iterations=int(sol['corrector_iterations'].max()),corrector_max_defect=float(sol['corrector_defect'].max()),
        preliminary_PM=preliminary,FVM_status=status,warnings=warnings,
        symmetry_M=float(np.max(abs(sol['M']-sol['M'][:,::-1]))),
        symmetry_theta_deg=float(np.rad2deg(np.max(abs(sol['theta']+sol['theta'][:,::-1])))),
        max_M_consistency=M_consistency,max_relative_EOS=eos)
    for name,frame in [('comparacao_centroides',comp),('metricas_globais',summary),('sensibilidade_MOC_centroides',conv),
        ('vazao_MOC',mass),('comparacao_relatorio_anterior',historical),('erros_regioes',pd.DataFrame(regions)),
        ('Prandtl_Meyer',pd.DataFrame([preliminary])),('Prandtl_Meyer_paredes_FVM',pd.DataFrame(wall))]:
        frame.to_csv(output/(name+'.csv'),index=False,encoding='utf-8-sig')
    np.savez_compressed(output/'campo_MOC_fino.npz',**sol)
    np.savez_compressed(output/'campo_MOC_reduzido.npz',**coarse)
    (output/'metadados.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    (output/'config_usada.json').write_text(json.dumps(asdict(cfg),indent=2),encoding='utf-8')
    print('Gerando graficos e relatorio...',flush=True)
    graphs=make_plots(output,d,comp,sol,coarse,cfg,mass,conv)
    pdf_report(output/'Relatorio_MOC_FVM.pdf',meta,summary,historical,graphs,cfg)
    text='VERIFICACAO MOC PLANAR x FVM\n\n'+summary.to_string(index=False)+'\n\n'+json.dumps(meta,indent=2,ensure_ascii=False)+'\n\nREFERENCIAS\n'+'\n'.join(REFERENCES)
    (output/'relatorio_numerico.txt').write_text(text,encoding='utf-8')
    print(summary.to_string(index=False)); print('\nResultados em:',output.resolve(),flush=True)
    return output,meta,summary


def self_test():
    """Testes independentes: inversao, duto uniforme e leque antes da interacao."""
    c=Config(); inv=InversePM(c.gamma)
    m=np.array([1.000001,1.001,1.05,1.3,2,5,12])
    assert np.max(abs(inv(pm(m,c.gamma))-m))<1e-7
    assert abs(float(inv(pm(1.001)+c.alpha))-1.290751275)<2e-8
    uniform=replace(c,alpha_deg=0,nx=70,ny=51)
    s=solve_moc(uniform,False)
    assert np.max(abs(s['M']-uniform.M_in))<1e-7
    assert np.max(abs(s['theta']))<1e-12
    short=replace(c,L=.003,nx=100,ny=301)
    s=solve_moc(short,False)
    end=replace(short,x0=short.L)
    t,n=initial_state(s['eta']*short.h(short.L),end,inv)
    assert np.mean(abs(s['M'][-1]-inv(n)))<.002
    assert np.max(abs(s['theta']+s['theta'][:,::-1]))<1e-10
    print('Autotestes OK: PM, escoamento uniforme, leque analitico e simetria.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--campo',type=Path,help='CSV/XLSX/XLS do campo final; sem argumento procura junto ao script.')
    parser.add_argument('--config',type=Path,help='JSON com campos da classe Config; defaults sao do relatorio NACA.')
    parser.add_argument('--saida',type=Path,help='Pasta NOVA de resultados; default e subpasta ao lado do campo final.')
    parser.add_argument('--resumo',type=Path,help='Resumo CSV da mesma execucao FVM.')
    parser.add_argument('--sheet',default='0',help='Indice numerico ou nome da aba Excel; default 0.')
    parser.add_argument('--autoteste',action='store_true')
    args=parser.parse_args()
    if args.autoteste: self_test();return
    cfg=Config(**json.loads(args.config.read_text(encoding='utf-8-sig'))) if args.config else Config()
    if cfg.coarse_nx>=cfg.nx or cfg.coarse_ny>=cfg.ny: raise ValueError('Malha reduzida deve ter menos pontos nas duas direcoes.')
    field=args.campo
    if field is None:
        base=Path(__file__).resolve().parent
        candidates=sorted(p for p in base.iterdir() if p.suffix.lower() in ['.csv','.xlsx','.xls'] and 'campo_final' in normalize(p.stem))
        if len(candidates)!=1: raise ValueError(f'Encontrados {len(candidates)} campos finais ao lado do script. Use --campo "arquivo.csv" para selecionar explicitamente.')
        field=candidates[0]
    if not field.is_file(): raise FileNotFoundError(field)
    sheet=int(args.sheet) if args.sheet.isdigit() else args.sheet
    run(field.resolve(),cfg,args.saida,sheet,args.resumo)

if __name__=='__main__':
    try: main()
    except Exception as exc:
        print(f'\nERRO: {exc}',file=sys.stderr)
        raise
