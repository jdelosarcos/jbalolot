import numpy as np
import plotly.graph_objects as go

def bars(table,x,y,z,title):
    xs=list(dict.fromkeys(table[x].astype(str))); ys=list(dict.fromkeys(table[y].astype(str))); fig=go.Figure()
    for j,row in table.iterrows():
        a=xs.index(str(row[x])); b=ys.index(str(row[y])); h=float(row[z])
        if not np.isfinite(h): continue
        fig.add_trace(go.Mesh3d(x=[a-.32,a+.32,a+.32,a-.32]*2,y=[b-.32,b-.32,b+.32,b+.32]*2,z=[0]*4+[h]*4,i=[0,0,4,4,0,0,1,1,2,2,3,3],j=[1,2,5,6,1,5,2,6,3,7,0,4],k=[2,3,6,7,5,4,6,5,7,6,4,7],color=['#0d9488','#315b87','#d99b43','#64748b'][b%4],hovertext=f'{row[x]} | {row[y]}: {h:.4g}',hoverinfo='text',showlegend=False))
    fig.update_layout(title=title,scene=dict(xaxis=dict(title=x,tickvals=list(range(len(xs))),ticktext=xs),yaxis=dict(title=y,tickvals=list(range(len(ys))),ticktext=ys),zaxis_title=z),height=510,margin=dict(l=0,r=0,b=0,t=45)); return fig

def curves(series,title,x,y):
    fig=go.Figure()
    for i,(name,a,b) in enumerate(series): fig.add_trace(go.Scatter3d(x=a,y=b,z=[i]*len(a),mode='lines+markers',name=name))
    fig.update_layout(title=title,scene=dict(xaxis_title=x,yaxis_title=y,zaxis=dict(title='Series',tickvals=list(range(len(series))),ticktext=[s[0] for s in series])),height=510); return fig
