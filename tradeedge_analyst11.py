import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go

st.set_page_config(page_title='AI TradeEdge India • Market Intelligence Analyst 11.0', layout='wide')
SYMBOLS={'NIFTY 50':'^NSEI','BANKNIFTY':'^NSEBANK','SENSEX':'^BSESN'}
CAPITAL=50000
RISK=250
DAILY=1000

def wilder(s,n=14):
    return s.ewm(alpha=1/n,adjust=False,min_periods=n).mean()

@st.cache_data(ttl=300)
def load(symbol,period):
    d=yf.download(symbol,period=period,interval='5m',auto_adjust=False,progress=False,threads=False)
    if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
    if d.empty: raise ValueError('Provider returned no candles')
    d=d.dropna(subset=['Open','High','Low','Close']).sort_index()
    d=d[~d.index.duplicated()]
    d.index=d.index.tz_localize('UTC') if d.index.tz is None else d.index
    d.index=d.index.tz_convert('Asia/Kolkata')
    d=d.between_time('09:15','15:25')
    return d[d.index+pd.Timedelta(minutes=5)<=pd.Timestamp.now(tz='Asia/Kolkata')]

def analyse(d):
    d=d.copy(); c=d.Close; h=d.High; l=d.Low
    d['EMA20']=c.ewm(span=20,adjust=False,min_periods=20).mean()
    d['EMA50']=c.ewm(span=50,adjust=False,min_periods=50).mean()
    change=c.diff(); g=wilder(change.clip(lower=0)); loss=wilder(-change.clip(upper=0))
    d['RSI']=100-100/(1+g/loss.replace(0,np.nan)); d.loc[(loss==0)&(g>0),'RSI']=100; d.loc[(loss==0)&(g==0),'RSI']=50
    tr=pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    d['ATR']=wilder(tr)
    up=h.diff(); down=-l.diff()
    p=100*wilder(up.where((up>down)&(up>0),0))/d.ATR.replace(0,np.nan)
    m=100*wilder(down.where((down>up)&(down>0),0))/d.ATR.replace(0,np.nan)
    d['ADX']=wilder(100*(p-m).abs()/(p+m).replace(0,np.nan))
    mid=(h+l)/2; upper=(mid+3*d.ATR).to_numpy(copy=True); lower=(mid-3*d.ATR).to_numpy(copy=True); close=c.to_numpy(); trend=np.zeros(len(d)); line=np.full(len(d),np.nan)
    for i in range(1,len(d)):
        if not np.isfinite(upper[i]): continue
        if not np.isfinite(line[i-1]): trend[i]=1; line[i]=lower[i]; continue
        if upper[i]>=upper[i-1] and close[i-1]<=upper[i-1]: upper[i]=upper[i-1]
        if lower[i]<=lower[i-1] and close[i-1]>=lower[i-1]: lower[i]=lower[i-1]
        trend[i]= (1 if close[i]>upper[i] else -1) if trend[i-1]<0 else (-1 if close[i]<lower[i] else 1)
        line[i]=lower[i] if trend[i]>0 else upper[i]
    d['Supertrend']=line; d['STdir']=trend
    # A 15-minute candle becomes available only at its closing timestamp.
    ht=d.Close.resample('15min',origin='start_day',label='right',closed='left').agg(['last','count']); ht=ht[ht['count']==3]['last']
    a=ht.ewm(span=20,adjust=False,min_periods=20).mean(); b=ht.ewm(span=50,adjust=False,min_periods=50).mean()
    direction=pd.Series(np.select([(ht>a)&(a>b),(ht<a)&(a<b)],[1,-1],default=0),index=ht.index)
    d['HTF']=direction.reindex(d.index+pd.Timedelta(minutes=5),method='ffill').to_numpy()
    d['Resistance']=h.rolling(20).max().shift(); d['Support']=l.rolling(20).min().shift()
    d['BullBreak']=(c>d.Resistance)&(c.shift()<=d.Resistance.shift())
    d['BearBreak']=(c<d.Support)&(c.shift()>=d.Support.shift())
    for side,sign in [('Bull',1),('Bear',-1)]:
        conditions=[d.HTF==sign, (c>d.EMA20)&(d.EMA20>d.EMA50) if sign==1 else (c<d.EMA20)&(d.EMA20<d.EMA50),d.RSI>55 if sign==1 else d.RSI<45,(d.ADX>20)&((p>m) if sign==1 else (m>p)),d.STdir==sign,d[side+'Break']]
        for j,x in enumerate(conditions): d[side+str(j)]=x
        d[side+'Score']=sum(x.astype(int)*w for x,w in zip(conditions,[25,20,10,15,10,20]))
    d['Ready']=d[['EMA50','ATR','ADX','RSI','HTF']].notna().all(axis=1)
    return d

def signal(r,threshold):
    if not r.Ready or not ('09:25'<=r.name.strftime('%H:%M')<'15:00'): return 0
    for side,sign in [('Bull',1),('Bear',-1)]:
        if r[side+'Score']>=threshold and all(r[side+str(i)] for i in [0,1,3,5]): return sign
    return 0

def backtest(d,threshold,slippage=1.,fee=10.):
    # Synthetic index units, not exchange lots or option contracts.
    trades=[]; equity=CAPITAL; pos=None; day=None; daily=0.; count=0; streak=0; pending=None
    for i in range(1,len(d)):
        r=d.iloc[i]; t=r.name; tm=t.strftime('%H:%M'); prev=d.iloc[i-1]
        if day!=t.date(): day=t.date(); daily=0.; count=0; streak=0; pending=None
        if pos is None and pending is not None and tm<'15:00':
            side,dist=pending; budget=min(RISK,DAILY+min(daily,0)); qty=int(max(0,budget-fee)//(dist+2*slippage)); entry=r.Open+side*slippage
            if qty>0 and equity>0 and count<3 and streak<2:
                pos=(side,entry,entry-side*dist,entry+side*dist*1.5,qty,t); count+=1
        pending=None
        if pos is not None:
            side,entry,stop,target,qty,start=pos
            hitstop=r.Low<=stop if side==1 else r.High>=stop
            hittarget=r.High>=target if side==1 else r.Low<=target
            reason=None
            if hitstop: raw=min(r.Open,stop) if side==1 else max(r.Open,stop); reason='Stop'
            elif hittarget: raw=target; reason='Target'
            elif tm>='15:20' or i==len(d)-1 or d.index[i+1].date()!=t.date(): raw=r.Close; reason='Session/data end'
            if reason:
                exitprice=raw-side*slippage; pnl=(exitprice-entry)*side*qty-fee; equity+=pnl; daily+=pnl; streak=streak+1 if pnl<0 else 0
                trades.append({'Entry time':start,'Exit time':t,'Direction':'Bullish' if side==1 else 'Bearish','Entry':entry,'Exit':exitprice,'Units':qty,'PnL':pnl,'Equity':equity,'Exit reason':reason}); pos=None
        if pos is None and count<3 and streak<2 and daily>-DAILY and equity>0 and i<len(d)-1:
            s=signal(r,threshold)
            if s and r.ATR>0: pending=(s,1.2*r.ATR)
    return pd.DataFrame(trades)

def chart(data, name, intraday=False):
    days=st.selectbox("Visible chart window", [1, 5, 20, 60, 252], index=1, key="window_"+name)
    dates=data.index.normalize().unique()
    d=data[data.index.normalize()>=dates[max(0,len(dates)-days)]]
    fig=go.Figure(go.Candlestick(x=d.index,open=d.Open,high=d.High,low=d.Low,close=d.Close,name=name))
    for col in ['EMA20','EMA50','Supertrend','SMA200']:
        if col in d: fig.add_scatter(x=d.index,y=d[col],name=col,mode='lines')
    fig.update_layout(height=780,template='plotly_dark',dragmode='pan',hovermode='x',margin=dict(l=15,r=15,t=30,b=15),legend=dict(orientation='h'),xaxis_rangeslider_visible=False)
    fig.update_xaxes(showspikes=True,spikemode='across',spikesnap='cursor',rangebreaks=[dict(bounds=['sat','mon'])]+([dict(bounds=[15.5,9.25],pattern='hour')] if intraday else []))
    fig.update_yaxes(side='right',fixedrange=False,showspikes=True,spikemode='across',tickformat=',.2f')
    st.caption('Scroll to zoom; drag to pan; use toolbar box zoom or autoscale; double-click to reset. Change visible window to rescale prices.')
    st.plotly_chart(fig,use_container_width=True,config={'scrollZoom':True,'displayModeBar':True,'displaylogo':False},key='chart_'+name)

@st.cache_data(ttl=86400)
def universe():
    return pd.read_csv('https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv')

@st.cache_data(ttl=3600)
def daily_batch(tickers):
    return yf.download(list(tickers),period='18mo',interval='1d',auto_adjust=True,group_by='ticker',progress=False,threads=4)

def rank_stock(d, benchmark):
    d=d.dropna(subset=['Open','High','Low','Close']).sort_index().copy()
    # Exclude current IST date conservatively, even after close.
    d=d[d.index.date < pd.Timestamp.now(tz='Asia/Kolkata').date()]
    if len(d)<201: raise ValueError('Insufficient daily history')
    c=d.Close; d['EMA20']=c.ewm(span=20).mean(); d['EMA50']=c.ewm(span=50).mean(); d['SMA200']=c.rolling(200).mean()
    ret=c.iloc[-1]/c.iloc[-64]-1; b=benchmark.reindex(c.index).dropna()
    if len(b)<64 or b.index[-1]!=c.index[-1] or b.index[-64]!=c.index[-64]: raise ValueError('Benchmark dates do not match')
    rs=ret-(b.iloc[-1]/b.iloc[-64]-1); vol=c.pct_change().tail(63).std()*np.sqrt(252); turnover=(c*d.Volume).tail(20).median(); last=d.iloc[-1]
    if not np.isfinite(turnover) or turnover<=0 or not np.isfinite(vol): raise ValueError('Missing liquidity or volatility')
    checks=[last.Close>last.SMA200,last.EMA50>last.SMA200,ret>0,rs>0,vol<=.35,turnover>=1e7]
    score=sum(w for w,ok in zip([25,15,15,20,15,10],checks) if ok)
    fresh=(pd.Timestamp.now(tz='Asia/Kolkata').date()-d.index[-1].date()).days<=5
    return d, {'Close (adjusted)':round(last.Close,2),'63d return %':round(ret*100,2),'Relative strength pp':round(rs*100,2),'Volatility %':round(vol*100,2),'Score':score,'As of':str(d.index[-1].date()),'Research status':'Review candidate' if score>=80 and all(checks[:2]) and checks[-1] and fresh else 'Watch / avoid for now','Fresh':fresh}

def stock_page():
    st.header('Equity research scanner'); st.info('Technical shortlist only. Earnings, debt, valuation and governance are not checked. Not buy recommendations.')
    try:
        upload=st.file_uploader('Optional: official Nifty 500 constituent CSV',type='csv')
        u=pd.read_csv(upload) if upload else universe()
        u=u.dropna(subset=['Symbol']).drop_duplicates('Symbol'); u['Symbol']=u.Symbol.astype(str).str.strip()
    except Exception as e:
        st.error(f'Constituent list unavailable: {e}. Upload the official CSV from NSE Indices.'); return
    sector=st.selectbox('Industry', ['All']+sorted(u.Industry.dropna().unique().tolist()) if 'Industry' in u else ['All'])
    if sector!='All': u=u[u.Industry==sector]
    limit=st.selectbox('Scan size (all can take several minutes)',[50,100,500]); u=u.head(limit)
    if st.button('Run equity scan'):
        results=[]; failures=[]; progress=st.progress(0); charts={}
        try:
            raw=daily_batch(('^NSEI',)); bench=raw['^NSEI'].Close if isinstance(raw.columns,pd.MultiIndex) else raw.Close
            for start in range(0,len(u),25):
                part=u.iloc[start:start+25]; tickers=tuple(part.Symbol+'.NS')
                try: raw=daily_batch(tickers)
                except Exception as e:
                    failures.extend([f'{x}: {e}' for x in part.Symbol]); continue
                for _,row in part.iterrows():
                    try:
                        ticker=row.Symbol+'.NS'; frame=raw[ticker] if isinstance(raw.columns,pd.MultiIndex) else raw
                        d,r=rank_stock(frame,bench); results.append({'Symbol':row.Symbol,'Industry':row.get('Industry','Unknown'),**r}); charts[row.Symbol]=d
                    except Exception as e: failures.append(f'{row.Symbol}: {e}')
                progress.progress(min(1,(start+len(part))/len(u)))
            st.session_state['equity_scan']=(results,failures,charts,len(u))
        except Exception as e: st.error(str(e))
    if 'equity_scan' not in st.session_state: return
    results,failures,charts,total=st.session_state['equity_scan']; st.write(f'Coverage: {len(results)} / {total} stocks; {len(failures)} failed. Results are from last completed scan, not necessarily current filters.')
    if failures:
        with st.expander('Unavailable stocks'): st.write(failures)
    if not results: return
    df=pd.DataFrame(results).sort_values(['Score','Relative strength pp'],ascending=False)
    st.dataframe(df,use_container_width=True,hide_index=True); st.download_button('Download equity rankings',df.to_csv(index=False),'equity_rankings.csv','text/csv')
    st.subheader('Industry momentum (scanned stocks only)'); st.dataframe(df.groupby('Industry')['63d return %'].agg(['median','count']).sort_values('median',ascending=False))
    selected=st.selectbox('Inspect stock',df.Symbol.tolist()); chart(charts[selected],selected)
    st.caption('Score weights: above SMA200 25, EMA50 above SMA200 15, positive 63-session return 15, outperform NIFTY 20, annualized volatility <=35% 15, median adjusted turnover >= Rs 1 crore 10. Heuristic, not validated or probability of profit.')


import sqlite3
from pathlib import Path
from datetime import datetime, timezone
DB=Path(__file__).with_name('tradeedge_local.sqlite3')
def connect():
    con=sqlite3.connect(DB)
    con.execute('CREATE TABLE IF NOT EXISTS holdings(symbol TEXT PRIMARY KEY, qty INTEGER, cost REAL)')
    con.execute('CREATE TABLE IF NOT EXISTS watch(symbol TEXT PRIMARY KEY, level REAL)')
    con.execute('CREATE TABLE IF NOT EXISTS paper(id INTEGER PRIMARY KEY, symbol TEXT, qty INTEGER, entry REAL, stop REAL, target REAL, opened TEXT, exit REAL, closed TEXT)')
    return con

def ticker_input(key):
    x=st.text_input('NSE symbol (example RELIANCE)', 'RELIANCE',key=key).strip().upper()
    return x if x.endswith('.NS') else x+'.NS'

@st.cache_data(ttl=3600)
def fundamentals(symbol):
    t=yf.Ticker(symbol); return t.info

@st.cache_data(ttl=300)
def quote(symbol):
    d=yf.Ticker(symbol).history(period='5d',interval='1d',auto_adjust=False)
    if d.empty: raise ValueError('No quote available')
    return float(d.Close.dropna().iloc[-1]),str(d.index[-1])

def fundamental_page():
    st.header('Fundamental research'); symbol=ticker_input('fund')
    if st.button('Fetch company fundamentals'):
        try:
            info=fundamentals(symbol)
            fields={'Trailing P/E':'trailingPE','Price / book':'priceToBook','Return on equity':'returnOnEquity','Revenue growth':'revenueGrowth','Earnings growth':'earningsGrowth','Debt / equity (provider units)':'debtToEquity','Profit margin':'profitMargins','Free cash flow':'freeCashflow'}
            st.subheader(info.get('longName',symbol)); rows=[]
            for label,k in fields.items():
                v=info.get(k); rows.append({'Metric':label,'Value':str(v) if v is not None else 'Unavailable'})
            st.dataframe(pd.DataFrame(rows),hide_index=True); st.caption('Provider-reported figures; ratios may be decimals. Verify filings and compare sector peers. No automatic buy rating.')
        except Exception as e: st.error(str(e))

def portfolio_page():
    st.header('Portfolio tracker'); symbol=ticker_input('portfolio'); qty=st.number_input('Total shares',1,1000000,1); cost=st.number_input('Average purchase price',min_value=0.01,value=100.0)
    with connect() as con:
        if st.button('Save / replace holding'): con.execute('INSERT OR REPLACE INTO holdings VALUES (?,?,?)',(symbol,qty,cost))
        if st.button('Remove selected holding'): con.execute('DELETE FROM holdings WHERE symbol=?',(symbol,))
        rows=[]
        for sym,q,c in con.execute('SELECT * FROM holdings'):
            try: price,stamp=quote(sym); rows.append({'Symbol':sym,'Shares':q,'Cost':q*c,'Value':q*price,'Unrealized P&L':q*(price-c),'Quote date':stamp})
            except Exception: rows.append({'Symbol':sym,'Shares':q,'Cost':q*c,'Quote date':'Unavailable'})
    if rows:
        d=pd.DataFrame(rows); st.dataframe(d); st.caption('Excludes dividends, fees and taxes; missing quotes are not valued.')
        if 'Value' in d: st.bar_chart(d.set_index('Symbol').Value)
    st.subheader('Risk sizing'); entry=st.number_input('Planned entry',min_value=.01,value=100.); stop=st.number_input('Planned stop',min_value=.01,value=95.)
    st.metric('Maximum modeled shares',int(min(CAPITAL/entry,max(0,RISK-10)/(entry-stop))) if entry>stop else 0); st.caption('Illustrative ₹10 fee reserve; gaps and slippage may increase losses.')

def intelligence_page():
    st.header('Watchlist and news'); sym=ticker_input('watch'); level=st.number_input('Price alert threshold',min_value=.01,value=100.)
    with connect() as con:
        if st.button('Save watch'): con.execute('INSERT OR REPLACE INTO watch VALUES (?,?)',(sym,level))
        if st.button('Remove watch'): con.execute('DELETE FROM watch WHERE symbol=?',(sym,))
        rows=[]
        for symbol,l in con.execute('SELECT * FROM watch'):
            try: price,stamp=quote(symbol); rows.append({'Symbol':symbol,'Price':price,'Threshold':l,'Status':'At or above' if price>=l else 'Below','Quote date':stamp})
            except Exception: rows.append({'Symbol':symbol,'Status':'Unavailable'})
        st.dataframe(pd.DataFrame(rows))
    st.caption('Threshold checks on page load only; no background or push alerts.')
    if st.button('Fetch news'):
        try:
            for item in yf.Ticker(sym).news[:15]:
                c=item.get('content',item); st.write(c.get('title','Untitled')); url=(c.get('canonicalUrl') or {}).get('url') or c.get('link');
                if url: st.write(url)
        except Exception as e: st.error(str(e))

def paper_page():
    st.header('Manual paper trading journal'); st.warning('Simulated cash equities only. Manual fills, no automatic stops or broker orders.')
    sym=ticker_input('paper'); entry=st.number_input('Simulated entry',min_value=.01,value=100.); stop=st.number_input('Planned stop',min_value=.01,value=95.); qty=st.number_input('Shares',1,100000,1)
    with connect() as con:
        rows=pd.read_sql_query('SELECT * FROM paper',con); closed=rows[rows.exit.notna()]; opened=rows[rows.exit.isna()]; pnl=((closed.exit-closed.entry)*closed.qty-10).sum(); today=pd.Timestamp.now(tz='Asia/Kolkata').date().isoformat(); now=pd.Timestamp.now(tz='Asia/Kolkata').isoformat(); dayclosed=closed[closed.closed.fillna('').str.startswith(today)]; daily=((dayclosed.exit-dayclosed.entry)*dayclosed.qty-10).sum(); reserved=(opened.entry*opened.qty).sum(); count=rows.opened.str.startswith(today).sum() if len(rows) else 0
        st.metric('Simulated realized equity',f'₹{CAPITAL+pnl:,.2f}')
        if st.button('Record simulated entry'):
            risk=(entry-stop)*qty+10
            streak=0
            for _,r in dayclosed.sort_values('closed',ascending=False).iterrows():
                if (r.exit-r.entry)*r.qty-10<0: streak+=1
                else: break
            if stop>=entry or risk>RISK or risk>DAILY+min(daily,0) or count>=3 or streak>=2 or entry*qty>CAPITAL+pnl-reserved or len(opened): st.error('Rejected: risk, cash, daily limit or existing open position.')
            else: con.execute('INSERT INTO paper(symbol,qty,entry,stop,target,opened) VALUES (?,?,?,?,?,?)',(sym,qty,entry,stop,entry+1.5*(entry-stop),now)); st.success('Simulated entry recorded. Refresh page to view.')
        st.dataframe(rows)
        if len(opened):
            ident=st.selectbox('Open trade ID',opened.id.tolist()); exit_price=st.number_input('Manual exit fill',min_value=.01,value=100.)
            if st.button('Record simulated exit'): con.execute('UPDATE paper SET exit=?,closed=? WHERE id=? AND exit IS NULL',(exit_price,now,int(ident))); st.success('Exit recorded. Refresh page.')
    st.caption('₹10 modeled round-trip fee; no real fill verification. Daily limits are entry checks, not guaranteed loss caps.')


@st.cache_data(ttl=300)
def analyst_news(sym):
    return yf.Ticker(sym).news or []

def daily_view(sym):
    raw=daily_batch((sym,))
    d=raw[sym] if isinstance(raw.columns,pd.MultiIndex) else raw
    d=d.dropna(subset=['Open','High','Low','Close']).sort_index().copy()
    d=d[d.index.date < pd.Timestamp.now(tz='Asia/Kolkata').date()]
    if len(d)<201: raise ValueError('Need at least 201 completed daily candles')
    c=d.Close
    d['EMA20']=c.ewm(span=20,adjust=False).mean(); d['EMA50']=c.ewm(span=50,adjust=False).mean(); d['SMA200']=c.rolling(200).mean()
    d['ATR']=wilder(pd.concat([d.High-d.Low,(d.High-c.shift()).abs(),(d.Low-c.shift()).abs()],axis=1).max(axis=1))
    return d

def horizon_view(d, horizon, relative=None):
    r=d.iloc[-1]; c=float(r.Close); atr=float(r.ATR)
    if horizon=='Swing':
        checks={'Price above EMA20':c>r.EMA20,'EMA20 above EMA50':r.EMA20>r.EMA50,'Positive 20-session return':c>d.Close.iloc[-21],'Fresh 20-session breakout':c>d.High.iloc[-21:-1].max()}
        dist=2*atr
    else:
        checks={'Price above SMA200':c>r.SMA200,'EMA50 above SMA200':r.EMA50>r.SMA200,'Positive 63-session return':c>d.Close.iloc[-64],'Outperforming NIFTY':relative is not None and relative>0}
        dist=3*atr
    fresh=(pd.Timestamp.now(tz='Asia/Kolkata').date()-d.index[-1].date()).days<=4
    status='Review bullish candidate' if all(checks.values()) and fresh else 'WAIT / REVIEW'
    if not fresh: status='WAIT — stale data'
    return status,checks,c,dist

def show_news(sym):
    st.subheader('News desk • evidence to review')
    try:
        items=analyst_news(sym)
        if not items: st.info('No headlines returned. News coverage is incomplete.')
        for item in items[:8]:
            c=item.get('content',item); title=c.get('title','Untitled'); url=(c.get('canonicalUrl') or {}).get('url') or c.get('link'); stamp=c.get('pubDate') or c.get('providerPublishTime'); provider=c.get('provider') or {}; source=provider.get('displayName','') if isinstance(provider,dict) else str(provider)
            if isinstance(stamp,(int,float)): stamp=str(pd.to_datetime(stamp,unit='s',utc=True))
            st.markdown('**'+str(title)+'**'); st.caption(f'{source or c.get("publisher","Unknown source")} | {stamp or "Time unavailable"}')
            if isinstance(url,str) and url.startswith(('https://','http://')): st.write(url)
    except Exception as e: st.warning('News unavailable: '+str(e))
    st.caption('Headlines are not verified catalysts or sentiment signals. No causal attribution or automatic news-based order.')

def analyst_home():
    st.markdown('### Your market briefing')
    st.caption('On-demand research • Indian market • delayed data • no real orders')
    if st.button('Refresh market briefing'): st.cache_data.clear()
    cols=st.columns(3)
    for col,(name,sym) in zip(cols,SYMBOLS.items()):
        with col:
            try:
                d=load(sym,'5d'); r=d.iloc[-1]; prev=d[d.index.date<r.name.date()]; change=(r.Close/prev.Close.iloc[-1]-1)*100 if len(prev) else None
                st.metric(name,f'{r.Close:,.2f}',f'{change:+.2f}% vs prior close' if change is not None else None); st.caption(str(r.name))
            except Exception as e: st.warning(name+': unavailable')
    st.divider()
    st.subheader('Ask your market analyst')
    sym=ticker_input('analyst'); horizon=st.radio('Trading horizon',['Intraday','Swing','Investment'],horizontal=True)
    if st.button('Analyse stock',type='primary'): st.session_state['analyst_request']=(sym,horizon)
    if st.session_state.get('analyst_request')!=(sym,horizon): st.info('Choose a stock and horizon, then analyse. Use the market scanner to discover candidates.'); return
    try:
        if horizon=='Intraday':
            d=analyse(load(sym,'1mo')); r=d.iloc[-1]; s=signal(r,80); fresh=pd.Timestamp.now(tz='Asia/Kolkata')-r.name<=pd.Timedelta(minutes=20); status=('Bullish setup' if s==1 else 'Bearish / exit review' if s==-1 else 'WAIT / NO TRADE') if fresh else 'WAIT — historical candle'; side='Bull' if r.BullScore>=r.BearScore else 'Bear'; checks={label:bool(r[side+str(i)]) for i,label in enumerate(['15-minute trend','EMA alignment','RSI momentum','ADX strength','Supertrend','Fresh breakout'])}; c=float(r.Close); dist=float(r.ATR)*1.2
        else:
            d=daily_view(sym); b=daily_view('^NSEI'); aligned=pd.concat([d.Close.rename('stock'),b.Close.rename('bench')],axis=1).dropna(); relative=None
            if len(aligned)>=64 and aligned.index[-1]==d.index[-1]: relative=float(aligned.stock.iloc[-1]/aligned.stock.iloc[-64]-aligned.bench.iloc[-1]/aligned.bench.iloc[-64])
            status,checks,c,dist=horizon_view(d,horizon,relative)
        st.subheader(status); st.caption(f'Price reference: {d.index[-1]} | Rules, not calibrated forecasts')
        a,b=st.columns(2)
        with a:
            st.markdown('**Why this decision?**')
            for k,v in checks.items(): st.write(('✓ ' if v else '✗ ')+k)
        with b:
            st.markdown('**Conditional long trade plan**')
            if np.isfinite(dist) and 0<dist<c:
                qty=max(0,int(min((RISK-10)//dist,CAPITAL//c))); st.metric('Reference price',f'₹{c:,.2f}'); st.write(f'Invalidation ₹{c-dist:,.2f} | 1.5R reference ₹{c+1.5*dist:,.2f}'); st.write(f'Maximum modeled shares: {qty} (₹250 budget incl. ₹10 fee reserve)')
                st.caption('Illustrative long scenario, not an order or forecast. No entry if setup is WAIT; gaps and costs can exceed risk.')
            else: st.info('Risk levels unavailable')
        if horizon=='Investment':
            try:
                f=fundamentals(sym); st.subheader('Business quality and valuation'); st.write({k:f.get(v,'Unavailable') for k,v in {'P/E':'trailingPE','Revenue growth':'revenueGrowth','Earnings growth':'earningsGrowth','Debt/equity':'debtToEquity','ROE':'returnOnEquity'}.items()}); st.caption('Fundamentals require peer and filing review; not included in technical status.')
            except Exception as e: st.warning('Fundamentals unavailable: '+str(e))
        show_news(sym)
        with st.expander('Inspect price chart',expanded=True): chart(d,sym+' analyst',horizon=='Intraday')
    except Exception as e: st.error('Analysis unavailable: '+str(e))
def impact_math(weights, moves, level):
    return np.asarray(weights,dtype=float)*np.asarray(moves,dtype=float)*float(level)/10000

def index_lab():
    st.header('Index intelligence | What-if simulator')
    idx=st.selectbox('Index',['NIFTY 50','SENSEX','NIFTY BANK','Other index'])
    st.caption('Upload official starting weights for the selected index. No current weights are assumed.')
    f=st.file_uploader('CSV: Symbol,Weight',type='csv',key='weights')
    st.download_button('Example CSV (fictional)', 'Symbol,Weight\nEXAMPLE_A,12\nEXAMPLE_B,8\n','weights_example.csv')
    date=st.date_input('Weight snapshot date'); level=st.number_input('Starting index level',min_value=1.,value=85000. if idx=='SENSEX' else 25000.)
    if f is None: return
    try:
        d=pd.read_csv(f)[['Symbol','Weight']]; d['Weight']=pd.to_numeric(d.Weight,errors='raise')
        if d.Symbol.isna().any() or d.Symbol.duplicated().any() or not np.isfinite(d.Weight).all() or (d.Weight<0).any() or d.Weight.sum()>100.1: raise ValueError('Invalid weights or duplicate symbols')
        d['Move %']=5.; d=st.data_editor(d,disabled=['Symbol','Weight'],hide_index=True)
        d['Points']=impact_math(d.Weight,d['Move %'],level); d['Index impact %']=d.Points/level*100
        if not np.isfinite(d['Move %']).all() or (d['Move %'] < -100).any(): raise ValueError('Enter finite price changes of at least -100%')
        st.subheader('Constituent weightage')
        ranked=d.sort_values('Weight',ascending=False)
        top=ranked.head(10)
        labels=top.Symbol.astype(str).tolist(); values=top.Weight.tolist()
        remainder=max(0.,100-sum(values))
        if remainder>0: labels.append('Other / uncovered weight'); values.append(remainder)
        fig=go.Figure(go.Pie(labels=labels,values=values,hole=.55,sort=False,textinfo='percent',hovertemplate='%{label}: %{value:.2f}%<extra></extra>'))
        fig.update_layout(height=400,margin=dict(l=10,r=10,t=15,b=10),legend=dict(orientation='h',y=-.1))
        st.plotly_chart(fig,use_container_width=True)
        st.subheader('Scenario contribution by stock')
        bars=d.sort_values('Points'); fig=go.Figure(go.Bar(x=bars.Points,y=bars.Symbol.astype(str),orientation='h',marker_color=['#16a34a' if v>=0 else '#dc2626' for v in bars.Points],hovertemplate='%{y}: %{x:+.2f} points<extra></extra>'))
        fig.update_layout(height=max(320,28*len(bars)+80),margin=dict(l=10,r=15,t=10,b=35),xaxis_title='Estimated index points',yaxis_title=None)
        st.plotly_chart(fig,use_container_width=True)
        st.caption('Green = positive scenario contribution; red = negative. Not observed live contributions.')
        st.metric('Estimated index change',f'{d.Points.sum():+.2f} points',f'{d.Points.sum()/level*100:+.4f}%'); st.metric('Scenario level',f'{level+d.Points.sum():,.2f}'); st.caption(f'Weight coverage {d.Weight.sum():.2f}% | Snapshot {date} | Other stocks unchanged. Fixed-weight scenario, not a forecast.'); st.dataframe(d.sort_values('Points',ascending=False),hide_index=True)
    except Exception as e: st.error(str(e))

@st.cache_data(ttl=90)
def radar_data(tickers, horizon):
    rows=[]; errors=[]
    for sym in tickers:
        try:
            if horizon=='Intraday':
                d=analyse(load(sym,'5d')); r=d.iloc[-1]; score=int(max(r.BullScore,r.BearScore)); side=signal(r,80); now=pd.Timestamp.now(tz='Asia/Kolkata'); fresh=now.date()==r.name.date() and now-r.name<=pd.Timedelta(minutes=20) and '09:25'<=now.strftime('%H:%M')<'15:00'; status=('Bullish setup' if side==1 else 'Bearish watch' if side==-1 else 'WAIT') if fresh else 'WAIT — stale / outside window'; dist=float(r.ATR)*1.2
            else:
                d=daily_view(sym); r=d.iloc[-1]; status,checks,_,dist=horizon_view(d,horizon,None); score=round(100*sum(checks.values())/len(checks)); status='Research only: '+status
            price=float(r.Close); qty=max(0,int(min(240//dist,50000//price))) if np.isfinite(dist) and 0<dist<price else 0
            rows.append({'Symbol':sym,'Evidence score':score,'Status':status,'Reference':round(price,2),'Long stop scenario':round(price-dist,2),'Long target scenario':round(price+1.5*dist,2),'Long qty scenario':qty,'Candle':str(r.name)})
        except Exception as e: errors.append(sym+': '+str(e))
    return rows,errors

def radar_panel(tickers,horizon):
    rows,errors=radar_data(tickers,horizon); st.caption('Last check '+str(pd.Timestamp.now(tz='Asia/Kolkata'))+' | '+str(len(rows))+'/'+str(len(tickers))+' covered | provider may delay data')
    if rows:
        d=pd.DataFrame(rows).sort_values('Evidence score',ascending=False); st.dataframe(d,hide_index=True,use_container_width=True); st.download_button('Save scan snapshot',d.to_csv(index=False),'scan.csv',key='radar_download')
    if errors: st.warning('\n'.join(errors))

def radar_page():
    st.header('Opportunity radar'); st.caption('Automatic technical screening of a small watchlist. Scores are not probabilities. Long levels are scenarios only, not short orders.')
    text=st.text_input('NSE symbols, comma separated','RELIANCE,HDFCBANK,ICICIBANK,SBIN,INFY,TCS,LT,BHARTIARTL'); tickers=tuple(dict.fromkeys(s.strip().upper()+'.NS' for s in text.split(',') if s.strip()))[:12]
    horizon=st.radio('Horizon',['Intraday','Swing','Investment'],horizontal=True,key='radar_horizon'); auto=st.checkbox('Refresh every 2 minutes while this page is open')
    if horizon=='Investment': st.info('Technical screening only; benchmark confirmation and fundamentals require separate review.')
    if not tickers: return
    if auto and hasattr(st,'fragment'):
        @st.fragment(run_every=120)
        def live(): radar_panel(tickers,horizon)
        live()
    else:
        if auto: st.warning('Automatic refresh requires a newer Streamlit version.')
        if st.button('Run scan',key='radar_run'): radar_panel(tickers,horizon)
    sym=st.selectbox('Inspect news for',tickers); 
    if st.button('Fetch headlines'): show_news(sym)

def event_lab():
    st.header('Historical event research'); st.caption('Upload verified events of one comparable category. Uses the first session strictly after the event date, avoiding ambiguous same-day timing. Not a news prediction model.')
    sym=ticker_input('event'); f=st.file_uploader('CSV with Date column (YYYY-MM-DD)',type='csv',key='event_csv'); n=st.selectbox('Forward sessions',[1,3,5,10]);
    if f is None or not st.button('Study historical reactions'): return
    try:
        dates=pd.to_datetime(pd.read_csv(f).Date,errors='raise').dt.date.unique(); d=daily_view(sym); b=daily_view('^NSEI'); a=pd.concat([d.Open.rename('open'),d.Close.rename('close'),b.Open.rename('bo'),b.Close.rename('bc')],axis=1).dropna(); out=[]
        for date in dates:
            ids=np.flatnonzero(a.index.date>date)
            if len(ids)<n or date<a.index[0].date(): continue
            i=ids[0]; j=i+n-1; ret=(a.close.iloc[j]/a.open.iloc[i]-1)*100; bench=(a.bc.iloc[j]/a.bo.iloc[i]-1)*100; out.append({'Event':str(date),'Entry session':str(a.index[i].date()),'Return %':ret,'Excess return pp':ret-bench})
        if not out: st.warning('No complete matching events in available history.'); return
        t=pd.DataFrame(out); st.metric('Events',len(t)); st.metric('Median excess return',f'{t["Excess return pp"].median():+.2f} pp'); st.metric('Positive returns',f'{(t["Return %"]>0).mean():.0%}'); st.dataframe(t); st.warning('Descriptive sample only; overlapping events and selection bias may distort results. No calibrated prediction.')
    except Exception as e: st.error(str(e))


# Automatic discovery and explicitly dated reference weights.
CORE = "RELIANCE HDFCBANK ICICIBANK BHARTIARTL LT SBIN INFY TCS ITC AXISBANK KOTAKBANK M&M MARUTI SUNPHARMA TITAN NTPC POWERGRID TATAMOTORS BAJFINANCE BAJAJFINSV HINDUNILVR HCLTECH TECHM WIPRO ADANIPORTS ULTRACEMCO JSWSTEEL TATASTEEL ASIANPAINT NESTLEIND".split()
@st.cache_data(ttl=86400)
def discover():
    try:
        u=pd.read_csv('https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv')
        names=u.Symbol.dropna().astype(str).unique().tolist()
        if len(names)!=50: raise ValueError('Unexpected constituent count')
        return names, 'Official NIFTY 50 constituent list'
    except Exception:
        return CORE, 'Fallback watchlist (not current index membership)'

@st.cache_data(ttl=120)
def scan_auto(names, horizon):
    syms=list(dict.fromkeys(list(SYMBOLS.values())+[x+'.NS' for x in names]))
    intraday=horizon=='Intraday'; interval='5m' if intraday else '1d'
    raw=yf.download(syms,period='5d' if intraday else '1y',interval=interval,group_by='ticker',auto_adjust=False,threads=4,progress=False,timeout=12)
    now=pd.Timestamp.now(tz='Asia/Kolkata'); rows=[]; errors=[]
    for sym in syms:
        try:
            d=raw[sym].dropna(subset=['Open','High','Low','Close']).sort_index().copy()
            if intraday:
                d.index=d.index.tz_localize('UTC') if d.index.tz is None else d.index
                d.index=d.index.tz_convert('Asia/Kolkata'); d=d.between_time('09:15','15:25'); d=d[d.index+pd.Timedelta(minutes=5)<=now]
            else:
                d=d[d.index.date<now.date()]
            if len(d)<(80 if intraday else 201): raise ValueError('Insufficient candles')
            c=d.Close; price=float(c.iloc[-1]); atr=float(wilder(pd.concat([d.High-d.Low,(d.High-c.shift()).abs(),(d.Low-c.shift()).abs()],axis=1).max(axis=1)).iloc[-1]); e20=c.ewm(span=20).mean().iloc[-1]; e50=c.ewm(span=50).mean().iloc[-1]; long=c.rolling(200).mean().iloc[-1] if not intraday else e50
            if not np.isfinite(atr) or atr<=0: raise ValueError('Invalid volatility')
            hi=float(d.High.iloc[-21:-1].max()); lo=float(d.Low.iloc[-21:-1].min()); momentum=float(c.iloc[-1]/c.iloc[-6]-1); bull=price>e20>e50; bear=price<e20<e50; side=1 if bull else -1 if bear else 0
            checks=[('Trend alignment',side!=0),('Momentum agrees',side*momentum>0),('Breakout proximity',side!=0 and (price>=hi-atr if side==1 else price<=lo+atr)),('Longer trend agrees',side!=0 and side*(price-long)>0)]
            score=sum(w for (_,ok),w in zip(checks,[35,25,20,20]) if ok); entry=max(price,hi) if side==1 else min(price,lo); dist=atr*(1.5 if intraday else 2); fresh=now.date()==d.index[-1].date() and now-d.index[-1]<=pd.Timedelta(minutes=20) and '09:25'<=now.strftime('%H:%M')<'15:00' if intraday else (now.date()-d.index[-1].date()).days<=4
            status='Conditional watch' if fresh and score>=80 and side else 'WAIT'; status='WAIT — stale / outside session' if not fresh else status
            rows.append(dict(symbol=sym,score=score,side=side,price=price,entry=entry,stop=entry-side*dist,target=entry+side*dist*1.5,status=status,stamp=str(d.index[-1]),reason=', '.join(k for k,v in checks if v),momentum=momentum*100,qty=max(0,int(min(240//dist,50000//entry))) if entry>0 and side==1 and sym not in SYMBOLS.values() else 0))
        except Exception as e: errors.append(sym+': '+str(e))
    return sorted(rows,key=lambda r:(r['status']=='Conditional watch',r['score']),reverse=True),errors


@st.cache_data(ttl=600)
def catalyst(sym):
    import re
    positive=r"\b(beat[s]? estimates|raises guidance|order win|wins order|profit rises|profit jumps|rating upgrade|buyback)\b"
    negative=r"\b(misses estimates|cuts guidance|profit falls|profit drops|rating downgrade|fraud|default|regulatory penalty)\b"
    events=[]
    try:
        for item in analyst_news(sym)[:10]:
            c=item.get('content',item); title=str(c.get('title','')); stamp=c.get('pubDate') or c.get('providerPublishTime')
            t=pd.to_datetime(stamp,unit='s',utc=True) if isinstance(stamp,(int,float)) else pd.to_datetime(stamp,utc=True,errors='coerce')
            if pd.isna(t) or not pd.Timedelta(0)<=pd.Timestamp.now(tz='UTC')-t<=pd.Timedelta(days=3): continue
            a=bool(re.search(positive,title,re.I)); b=bool(re.search(negative,title,re.I)); direction=int(a)-int(b)
            events.append((title,direction,str(t)))
    except Exception: pass
    return events

@st.cache_data(ttl=1800)
def historical_pattern(sym,side):
    d=daily_view(sym); c=d.Close; e20=c.ewm(span=20).mean(); e50=c.ewm(span=50).mean()
    mask=(side*(c-e20)>0)&(side*(e20-e50)>0)&(side*c.pct_change(5)>0)
    # Nonoverlapping five-session forward returns, excluding unresolved outcomes.
    vals=(c.shift(-5)/c-1)[mask].dropna().iloc[::5]*100
    return len(vals),float(vals.median()) if len(vals) else None,float((vals*side>0).mean()) if len(vals) else None

def global_page():
    st.header('Global market context'); st.caption('Provider daily closes; not synchronized live quotes')
    for label,sym in [('S&P 500','^GSPC'),('Nasdaq','^IXIC'),('Nikkei','^N225'),('Brent crude','BZ=F'),('Gold','GC=F'),('USD/INR','INR=X')]:
        try:
            d=yf.Ticker(sym).history(period='5d'); c=d.Close.dropna(); st.metric(label,f'{c.iloc[-1]:,.2f}',f'{(c.iloc[-1]/c.iloc[-2]-1)*100:+.2f}%'); st.caption(str(c.index[-1]))
        except Exception: st.warning(label+' unavailable')


def auto_home():
    st.header('Your market analyst'); st.caption('Automatic discovery • research only • no real orders')
    names,source=discover(); st.caption(source)
    horizon=st.radio('Horizon',['Intraday','Swing','Investment'],horizontal=True)
    if st.button('Refresh now'): st.cache_data.clear()
    auto=st.checkbox('Refresh every 2 minutes while open',value=True)
    def panel():
        with st.spinner('Screening stocks and indices…'):
            rows,errors=scan_auto(tuple(names),horizon)
        st.caption(f'{len(rows)}/{len(names)+3} instruments analysed | {pd.Timestamp.now(tz="Asia/Kolkata"):%d %b %H:%M IST}')
        if not rows: st.error('No usable market data. No signals.'); return
        eligible=[r for r in rows if r['status']=='Conditional watch']; st.metric('Conditional research candidates',len(eligible))
        if not eligible: st.warning('No eligible setup. Showing strongest research watchlist only.')
        if horizon=='Investment': st.info('Technical shortlist only — valuation and financial review required.')
        shortlist=(eligible or rows)[:8]
        for r in shortlist:
            r['events']=catalyst(r['symbol'])
            r['news_alignment']=sum(e[1]*r['side'] for e in r['events'])
        shortlist=sorted(shortlist,key=lambda r:(r['status']=='Conditional watch',r['score'],r['news_alignment']),reverse=True)
        for r in shortlist[:5]:
            with st.container(border=True):
                st.subheader(r['symbol']+' · '+('Bullish' if r['side']==1 else 'Bearish' if r['side']==-1 else 'Mixed'))
                st.write(r['status']+' | Evidence score '+str(r['score'])+'/100'); st.caption(r['stamp']); st.write(r['reason'] or 'No aligned evidence')
                if r['side'] and r['status']=='Conditional watch' and horizon!='Investment':
                    st.write(f"Conditional trigger {r['entry']:.2f} | Invalidation {r['stop']:.2f} | 1.5R reference {r['target']:.2f}")
                    st.caption('Index levels are not option prices. Bearish views are research, not overnight cash short orders.')
                    if r['qty']: st.write(f"Modeled maximum {r['qty']} shares; ₹250 risk including ₹10 reserve")
                st.caption('Headline alignment: '+str(r['news_alignment'])+' (unverified keyword heuristic; tie-break only)')
                for title,direction,stamp in r['events'][:2]: st.write(title); st.caption(stamp)
                if r['side']:
                    try:
                        n,median,hit=historical_pattern(r['symbol'],r['side'])
                        if n>=10: st.write(f'Historical daily trend analogues: {n} nonoverlapping samples; median five-session return {median:+.2f}%; direction matched {hit:.0%}. Not an event study or forecast.')
                        else: st.caption('Insufficient historical analogues.')
                    except Exception: st.caption('Historical analogue data unavailable.')
                with st.expander('Recent news and sources'):
                    show_news(r['symbol'])
        st.dataframe(pd.DataFrame(rows)[['symbol','status','score','price','momentum','stamp']],hide_index=True)
        if errors:
            with st.expander('Data coverage failures'): st.write(errors)
    if auto and hasattr(st,'fragment'): st.fragment(run_every=120)(panel)()
    else: panel()

# Historical partial reference from prior specification, not verified current weights.
REFERENCE={'HDFCBANK':9.95,'ICICIBANK':9.39,'RELIANCE':7.30,'BHARTIARTL':5.63,'LT':4.25,'INFY':3.92,'SBIN':3.73,'AXISBANK':3.28,'KOTAKBANK':3.19,'BAJFINANCE':2.40}
BANK_REFERENCE={'HDFCBANK':18.37,'ICICIBANK':13.55,'AXISBANK':10.02,'SBIN':9.93,'KOTAKBANK':9.67,'FEDERALBNK':6.27,'INDUSINDBK':5.35,'AUBANK':4.97,'BANKBARODA':4.34,'IDFCFIRSTB':4.12}
@st.cache_data(ttl=120)
def index_moves(symbols,idx):
    raw=yf.download(list(symbols)+[idx],period='5d',interval='5m',group_by='ticker',auto_adjust=False,progress=False,threads=4,timeout=12)
    def series(sym):
        c=raw[sym].Close.dropna(); c.index=c.index.tz_localize('UTC') if c.index.tz is None else c.index; c.index=c.index.tz_convert('Asia/Kolkata'); c=c.between_time('09:15','15:25'); return c[c.index+pd.Timedelta(minutes=5)<=pd.Timestamp.now(tz='Asia/Kolkata')]
    b=series(idx); stamp=b.index[-1]; prev=b[b.index.date<stamp.date()]; base=float(prev.iloc[-1]); out={}
    for sym in symbols:
        try:
            c=series(sym); p=c[c.index.date<stamp.date()]; out[sym]=(float(c.loc[stamp])/float(p.iloc[-1])-1)*100
        except Exception: pass
    return base,float(b.iloc[-1]),str(stamp),out,b

def auto_index():
    st.header('Index intelligence'); idx=st.selectbox('Index',list(SYMBOLS)); sym=SYMBOLS[idx]
    weights=REFERENCE if idx=='NIFTY 50' else BANK_REFERENCE if idx=='BANKNIFTY' else {}
    if weights: st.warning('Official historical top-ten weights: '+('30 October 2026' if idx=='NIFTY 50' else '30 April 2026')+'. Not current weights.')
    if weights:
        st.plotly_chart(go.Figure(go.Pie(labels=list(weights)+['Other / unknown'],values=list(weights.values())+[100-sum(weights.values())],hole=.55)).update_layout(title='Constituent weightage reference'),use_container_width=True)
    if not weights: st.info('Current official weights unavailable for this index. Showing index movement; no invented constituent contributions.')
    try:
        base,last,stamp,moves,b=index_moves(tuple(x+'.NS' for x in weights),sym)
        st.metric(idx,f'{last:,.2f}',f'{(last/base-1)*100:+.2f}%'); st.caption('Last completed provider candle: '+stamp+' | May be delayed')
        st.plotly_chart(go.Figure(go.Scatter(x=b.index[b.index.date==b.index[-1].date()],y=b[b.index.date==b.index[-1].date()],mode='lines')).update_layout(height=300,title='Latest session index movement'),use_container_width=True)
        if weights:
            st.subheader('Estimated session contribution')
            d=pd.DataFrame([{'Stock':k,'Weight':w,'Move %':moves.get(k+'.NS',np.nan)} for k,w in weights.items()]); d['Estimated points']=d.Weight*d['Move %']*base/10000; valid=d.dropna().sort_values('Estimated points'); st.caption(f'Approximate contribution using historical weights; matched price coverage {valid.Weight.sum():.2f}% of index.')
            st.plotly_chart(go.Figure(go.Bar(x=valid['Estimated points'],y=valid.Stock,orientation='h',marker_color=['#16a34a' if x>=0 else '#dc2626' for x in valid['Estimated points']])),use_container_width=True); st.dataframe(d,hide_index=True)
    except Exception as e: st.error('Market movement unavailable: '+str(e))
    if weights:
        st.subheader('Weightage reference'); st.plotly_chart(go.Figure(go.Bar(x=list(weights.values()),y=list(weights),orientation='h')),use_container_width=True)
    with st.expander('Official weight import / what-if simulator'): index_lab()

st.markdown("""<style>
.block-container {max-width: 1450px; padding-top: 2rem;}
[data-testid="stMetric"] {border:1px solid #64748b55; border-radius:14px; padding:16px;}
[data-testid="stSidebar"] {border-right:1px solid #64748b44;}
</style>""",unsafe_allow_html=True)
st.title('AI TradeEdge India • Market Intelligence Analyst 11.0')
st.warning('RESEARCH ONLY • Delayed index data • No broker orders • No option premium signals')
workspace=st.sidebar.radio('Workspace',['Opportunity radar','Index intelligence','Global markets','Historical event research','Personal analyst','Index trading research','Equity investment research','Fundamental analysis','Portfolio and risk','Watchlist and news','Paper trading'])
pages={'Global markets':global_page,'Opportunity radar':auto_home,'Index intelligence':auto_index,'Historical event research':event_lab,'Personal analyst':analyst_home,'Equity investment research':stock_page,'Fundamental analysis':fundamental_page,'Portfolio and risk':portfolio_page,'Watchlist and news':intelligence_page,'Paper trading':paper_page}
if workspace in pages:
    pages[workspace](); st.stop()
market=st.sidebar.selectbox('Market',list(SYMBOLS)); period=st.sidebar.selectbox('History',['5d','1mo','60d'],index=1); threshold=st.sidebar.slider('Minimum setup score',70,100,80)
if st.sidebar.button('Refresh data'): st.cache_data.clear()
results={}; rows=[]
for name,symbol in SYMBOLS.items():
    try:
        d=analyse(load(symbol,period)); r=d.iloc[-1]; results[name]=d; s=signal(r,threshold)
        rows.append({'Market':name,'Trend':('Sideways / weak' if not r.Ready or r.ADX<=20 or r.HTF==0 else 'Bullish' if r.HTF==1 else 'Bearish'),'Bull score':r.BullScore,'Bear score':r.BearScore,'Last candle (IST)':str(r.name),'Historical setup': 'Bullish' if s==1 else 'Bearish' if s==-1 else 'WAIT'})
    except Exception as e: rows.append({'Market':name,'Historical setup':'Data unavailable: '+str(e)})
st.subheader('Market scanner'); st.dataframe(pd.DataFrame(rows),hide_index=True,use_container_width=True)
if market not in results: st.stop()
d=results[market]; r=d.iloc[-1]; s=signal(r,threshold)
a,b,c,e=st.columns(4); a.metric('Reference capital','₹50,000'); b.metric('Risk budget','₹250'); c.metric('Daily loss limit','₹1,000'); e.metric('Index close',f'{r.Close:,.2f}')
st.subheader('Decision: '+('BULLISH SETUP — research only' if s==1 else 'BEARISH SETUP — research only' if s==-1 else 'WAIT / NO TRADE'))
st.caption(f'Last completed candle: {r.name}. This is a historical evaluation, not a live alert.')
side='Bull' if r.BullScore>=r.BearScore else 'Bear'
labels=['15-minute trend agrees','EMA trend agrees','RSI momentum agrees','ADX and directional strength agree','Supertrend agrees','Fresh breakout / breakdown']
st.write(f'Bullish score: {r.BullScore}/100 | Bearish score: {r.BearScore}/100. Scores measure rule alignment, not win probability.')
for j,label in enumerate(labels): st.write(('✅ ' if r[side+str(j)] else '❌ ')+label+' ('+side.lower()+')')
if not r.Ready: st.info('Insufficient indicator warm-up data; choose a longer history.')
if s:
    dist=1.2*r.ATR; st.write(f'Index reference only: close {r.Close:.2f} | stop {r.Close-s*dist:.2f} | target {r.Close+s*dist*1.5:.2f}. Actual simulated entry uses the next candle open.')
st.info('Option strike, premium, lot size and liquidity are not verified. No executable CE/PE trade is generated.')
chart(d,market,True)
st.subheader('Historical index-proxy backtest')
st.caption('Synthetic index units, next-bar entry, stop-first if both levels hit, 1 index point slippage per side and ₹10 round-trip modeled fee. Not actual option returns. Gaps can exceed risk budgets.')
t=backtest(d,threshold)
if t.empty: st.info('No eligible simulated trades in this sample.')
else:
    pnl=t.PnL; curve=pd.Series([CAPITAL]+t.Equity.tolist()); dd=(curve.cummax()-curve).max(); losses=-pnl[pnl<0].sum(); pf=pnl[pnl>0].sum()/losses if losses else np.nan
    a,b,c,e,f=st.columns(5); a.metric('Net proxy P&L',f'₹{pnl.sum():,.2f}'); b.metric('Win rate',f'{(pnl>0).mean():.1%}'); c.metric('Profit factor',f'{pf:.2f}' if np.isfinite(pf) else 'N/A'); e.metric('Trades',len(t)); f.metric('Closed-trade drawdown',f'₹{dd:,.2f}')
    st.line_chart(t.set_index('Exit time').Equity); st.dataframe(t,use_container_width=True); st.download_button('Download trade report',t.to_csv(index=False),'tradeedge_backtest.csv','text/csv')
    if len(t)<200: st.warning('Small sample: do not infer a reliable trading edge.')
