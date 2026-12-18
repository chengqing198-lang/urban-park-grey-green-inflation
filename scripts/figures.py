"""Vector displays from the released estimates. Requires Times New Roman."""
from common import *
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
for k,file in [('R','times'),('B','timesbd')]:fm.registerFont(TTFont(k,str(Path(os.environ.get('FONTDIR',str(Path(os.environ.get('WINDIR','.'))/'Fonts')))/(file+'.ttf'))))
W=159.2*72/25.4
ink='#183247';teal='#00756C';rust='#AF4829';blue='#345DA0';gold='#A854C3'
def read(n):return pd.read_csv(T/(n+'.csv'))
def txt(x,y,s,sz=9,b=False,col=ink,align=0):
    s=str(s).replace('-','−') if isinstance(s,(float,int)) else str(s)
    f='B' if b else 'R'
    c.setFont(f,sz);c.setFillColor(col)
    L=fm.stringWidth(s,f,sz)
    assert x-align*L>=0 and x+(1-align)*L<W,s
    c.drawString(x-align*L,H-y,s)
def line(x,y,u,v,color,width=.6):
    c.setStrokeColor(color);c.setLineWidth(width);c.line(x,H-y,u,H-v)
def num(v,d):return (f'{v:+.{d}f}' if abs(v)>1e-9 else '0').replace('-','−')
def panel(y,title,rows,ticks,d,step):
    txt(5,y+14,title[0],12,True,teal);txt(24,y+14,title[2:],10.5,True)
    y+=25;end=y+step*len(rows)
    left,right=147,391
    def xx(x):return left+(x-ticks[0])/(ticks[-1]-ticks[0])*(right-left)
    for t in ticks:
        x=xx(t);line(x,y,x,end,ink if t==0 else '#CFD8DC',.8 if t==0 else .4)
        txt(x,end+12,t,9,align=.5)
    for i,(lab,m,l,h,color) in enumerate(rows):
        j=y+(i+.5)*step
        if i>0:line(5,j-step/2,445,j-step/2,'#E2E8EB',.4)
        txt(6,j+3,lab,9.5)
        assert l>=ticks[0] and h<=ticks[-1],(lab,l,h)
        line(xx(l),j,xx(h),j,color,1.3)
        for a in [l,h]:line(xx(a),j-2.3,xx(a),j+2.3,color,.9)
        c.setFillColor(color)
        if color in [rust,gold]:c.rect(xx(m)-2.7,H-j-2.7,5.4,5.4,fill=1,stroke=0)
        else:c.circle(xx(m),H-j,3.1,fill=1,stroke=0)
        txt(445,j+3,num(m,d),9.5,True,color,1)
    return end+23
def fig(name,*panels):
    global H,c
    H=sum(48+len(p[1])*p[-1] for p in panels)
    c=Canvas(str(ROOT/'outputs/figures'/('Fig'+str(name)+'.pdf')),pagesize=(W,H),initialFontName='R',invariant=1)
    c.setTitle(panels[0][0][2:]);c.setAuthor('')
    y=0
    for p in panels:y=panel(y,*p)
    c.save()
def row(label,r,color=teal,k='pct'):
    return (label,r[k],r.low,r.high,color)
def effect(label,r,color=teal):
    return (label,r.pct_per_within_sample_1sd,r.pct_1sd_ci95_low,r.pct_1sd_ci95_high,color)
t=read('thermal');orig=read('original');b=read('blocks');m=read('markets')
temp=['Coolest','Middle','Hottest'];labs=['Cooling','AE64','Crowns','NDVI'];cols=[blue,rust,teal,gold]
fig(2,('a  Hangzhou estate rent per SD (%)', [row('Crowns, original scale',orig.iloc[1])]+[effect(l,b.iloc[j],col) for l,j,col in zip(['Crowns, sample scale','Crowns, joint','NDVI, joint','AE64, joint'],[0,3,4,5],[teal,teal,gold,rust])],[-20,-10,0,10,20,30],2,16),
 ('b  Resale gradients by heat group (% per °C or scaled increment)',[row(temp[i//4]+'   /   '+labs[i%4],r,cols[i%4]) for i,r in t.iterrows()],[-10,-5,0,5,10,15,20],3,15))
de=read('decomposition')
fig(3,*[(letter+'  '+name+'   /   log price component',[ (lab+'   /   '+q,float(r[k]),float(r[k]),float(r[k]),col) for i,r in de.iloc[j:j+3].iterrows() for lab,k,col in [('Environment','environment',teal),('Development','renewal',rust)] for q in [['all','physical','LST'][i%3]]],[-.03,0,.03,.06,.09,.12],4,18) for j,letter,name in [(0,'a','Nine nodes'),(3,'b','National resales')]])
sp=read('splits');sel=read('selection');cal=read('calendar')
fig(4,('a  Adjacent temperature change relative to the outer ring (°C)',[row(l,cal.iloc[i],teal,'estimate') for l,i in zip(['All summers','Last pre-summer baseline','Omit 2022','Park and year effects'],[0,1,2,4])],[-.8,-.4,0,.4,.8],3,20),
 ('b  Low minus high nightlights group (°C)',[row(name+'   /   '+rule,sp.iloc[j+i],col,'difference') for j,name in [(0,'100 parks'),(4,'36 parks')] for i,rule,col in [(0,'pre',teal),(1,'2017',blue),(2,'post',rust)]],[-1.5,-1,-.5,0,.5,1,1.5],3,19))
sc=read('scenarios')
fig(5,*[(title,[row(l,sc.iloc[j+i],col,'value') for i,(l,col) in enumerate(zip(['Zero supply','National   /   100 parks','Pre   /   low','Pre   /   high','Post   /   low','Post   /   high','Pre   /   high minus low','Post   /   high minus low'],[ink,blue,teal,teal,rust,rust,teal,rust]))],ticks,d,17) for j,title,ticks,d in [(8,'a  Conditional annual rent change (million CNY per year)',[-1.5,-1,-.5,0,.5,1,1.5],3),(0,'b  Conditional stock change (million CNY)',[-80,-40,0,40,80],2)]])
fig('S1',('a  Resale gradients per sample SD (%)',[effect(label+'   /   '+key,m.iloc[j+i],col) for j,label in [(14,'785, area'),(21,'785, no area'),(28,'1,389, no area')] for key,i,col in [('crowns',0,teal),('joint crowns',4,teal),('joint NDVI',5,gold),('joint AE64',6,rust)]],[-10,0,10,20,30],2,18))
def triple(l,x):return [effect(l+'   /   '+k,r,col) for k,(_,r),col in zip(['crowns','NDVI','AE64'],x.iterrows(),[teal,gold,rust])]
fig('S2',('a  Joint rent gradients per sample SD (%)',triple('390 estates',b.iloc[3:6])+triple('408 units',b.iloc[9:12])+triple('391 leases',m.iloc[4:7])+triple('633 leases',m.iloc[11:14]),[-20,-10,0,10,20,30],2,18))
land=read('land')
fig('S3',('a  Beijing auction gradients (% per °C, sample SD or dB)',[row(label+'   /   '+k,land.iloc[j+i],col) for j,label in [(0,'Commercial 57'),(9,'Industrial 113'),(18,'Industrial 141')] for i,k,col in zip([5,6,7,8,1],['cooling','crowns','NDVI','AE64','SAR'],[blue,teal,gold,rust,ink])],[-60,-40,-20,0,20,40,60,80],2,17))
fig('S4',('a  Summer temperature change from year −1 (°C)',[row('Year '+str(int(r.spec))+'   /   '+str(int(r.n))+' parks',r,blue if r.spec<0 else teal,'estimate') for _,r in read('dynamic').iterrows()],[-1.5,-1,-.5,0,.5,1],3,19))
fig('S5',('a  Adjacent temperature change (°C)',[(lab,r.r1_cooling_est_c,r.ci95_low,r.ci95_high,teal) for lab,r in zip(['All 100','Stable 48','Balanced 48','Mature core 14'],sel.itertuples())],[-.8,-.4,0,.4,.8],3,21),('b  Detectable change at 80% power (°C)',[(lab,r.MDE_80_c,0,r.MDE_80_c,rust) for lab,r in zip(['All 100','Stable 48','Balanced 48','Mature core 14'],sel.itertuples())],[0,.2,.4,.6,.8],3,21))
fig('S6',('a  Low minus high nightlights group by region (°C)',[row(name+'   /   '+rule,sp.iloc[j+i],col,'difference') for j,name in [(8,'Qinling South'),(12,'Canals')] for i,rule,col in [(0,'pre',teal),(1,'2017',blue),(2,'post, strict',rust),(3,'post, median',gold)]],[-1.5,-1,-.5,0,.5,1,1.5],3,22))