import plotly.express as px
import plotly.graph_objects as go
PALETTE=['#087F8C','#315B87','#D99B43','#64748B','#8B5CF6']
def style(fig,title):
    fig.update_layout(title=title,template='plotly_white',height=440,margin=dict(l=25,r=25,t=65,b=40),legend_title_text='',font=dict(color='#14283F'),hovermode='closest')
    return fig
def bars(table,x,y,z,title):
    t=table.copy(); t[y]=t[y].astype(str)
    if title in ['Pairwise associations','Confusion matrix']:
        p=t.pivot(index=y,columns=x,values=z)
        fig=go.Figure(go.Heatmap(z=p.values,x=p.columns.tolist(),y=p.index.tolist(),colorscale='Blues',text=p.round(3).values,texttemplate='%{text}'))
        fig.update_xaxes(title=x); fig.update_yaxes(title=y)
    else:
        t[x]=t[x].astype(str)
        fig=px.bar(t,x=x,y=z,color=y,barmode='group',color_discrete_sequence=PALETTE)
        fig.update_xaxes(automargin=True)
    return style(fig,title)
def curves(series,title,x,y):
    fig=go.Figure()
    for i,(name,a,b) in enumerate(series):
        fig.add_trace(go.Scatter(x=a,y=b,mode='lines+markers',name=name,line=dict(color=PALETTE[i%len(PALETTE)],dash='dash' if name in ['Ideal','Chance'] else 'solid')))
    fig.update_xaxes(title=x,range=[0,1]); fig.update_yaxes(title=y,range=[0,1.03]); return style(fig,title)
