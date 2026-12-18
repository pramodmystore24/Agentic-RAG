import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle

W,H=1600,1060
fig=plt.figure(figsize=(W/100,H/100),dpi=200)
ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,W); ax.set_ylim(H,0); ax.axis("off")
fig.patch.set_facecolor("#f6f8fb")
F="DejaVu Sans"

def rbox(x,y,w,h,fc,ec,lw=2.5,r=16,shadow=True,z=2):
    if shadow:
        ax.add_patch(FancyBboxPatch((x+3,y+5),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc="#000",ec="none",alpha=0.10,zorder=z-0.5))
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0,rounding_size={r}",fc=fc,ec=ec,lw=lw,zorder=z))

def T(x,y,s,size=11,color="#1b1b1b",weight="normal",ha="left",z=5,**k):
    ax.text(x,y,s,fontsize=size,color=color,fontweight=weight,ha=ha,va="center",family=F,zorder=z,**k)

def node(x,y,w,h,fc,ec,n,title,sub=None,lines=()):
    rbox(x,y,w,h,fc,ec)
    ax.add_patch(Circle((x+26,y+26),15,fc=ec,ec="none",zorder=6))
    T(x+26,y+26,str(n),11,"#fff","bold","center",7)
    T(x+50,y+26,title,11,"#1b1b1b","bold")
    yy=y+52
    if sub: T(x+50,y+46,sub,9.5,"#546e7a","bold"); yy=y+72
    for l in lines:
        bold=l.startswith("*")
        T(x+18,yy,l.lstrip("*"),10,"#37474f","bold" if bold else "normal"); yy+=21

def arrow(pts,color="#37474f",dash=False,lw=2.4):
    for i in range(len(pts)-2):
        ax.plot([pts[i][0],pts[i+1][0]],[pts[i][1],pts[i+1][1]],color=color,lw=lw,ls=(0,(4,3)) if dash else "-",solid_capstyle="round",zorder=3)
    p0,p1=pts[-2],pts[-1]
    ax.add_patch(FancyArrowPatch(p0,p1,arrowstyle="-|>",mutation_scale=18,color=color,lw=lw,ls=(0,(4,3)) if dash else "-",shrinkA=0,shrinkB=0,zorder=3))

def pill(x,y,t,color):
    ax.text(x,y,t,fontsize=8.5,color=color,fontweight="bold",ha="center",va="center",family=F,zorder=8,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8",fc="#fff",ec=color,lw=1.3))

# title
T(800,50,"AGENTIC RAG ARCHITECTURE",25,"#1a237e","bold","center")
T(800,84,"LangGraph  ·  Groq LLM  ·  pgvector  ·  Tavily web search",13.5,"#546e7a","bold","center")
T(800,106,"Private knowledge first. Grade the evidence. Fall back to the web only when needed. Always say where the answer came from.",10.5,"#78909c","normal","center")

# flow frame
rbox(520,125,870,650,"#ffffff","#b0bec5",2,22,False,1)
T(545,150,"AGENTIC RAG FLOW  (LangGraph orchestrated)",11.5,"#455a64","bold")

node(40,175,190,200,"#ede7f6","#5e35b1",1,"User",None,["Asks a question","in natural language"])
node(265,155,235,260,"#e3f2fd","#1565c0",2,"Router","(LLM)",["Understand the question","and pick the first step.","","*Decision:","•  KB  –  IT / RAG question","•  Direct  –  greeting / chat"])
node(580,175,230,170,"#e8f5e9","#2e7d32",3,"Retrieve from KB",None,["Semantic search in the","pgvector store (Top-K)","384-d MiniLM embeddings"])
node(860,175,240,170,"#fff8e1","#f9a825",4,"Grade KB Evidence","(LLM)",["Can the KB context answer","the question?","Output:  good  /  weak"])
node(1150,175,210,170,"#e8f5e9","#2e7d32",7,"Answer from KB","(LLM)",["Grounded answer using","only the private KB","context.  Source: KB."])
node(580,415,230,170,"#e3f2fd","#1565c0",5,"Web Search","(Tavily)",["Search the web for","current, relevant info","when the KB is weak."])
node(860,415,240,170,"#fff8e1","#f9a825",6,"Grade Web Evidence","(LLM)",["Is the web evidence good","enough to answer?","Output:  good  /  weak"])
node(1150,415,210,170,"#e8f5e9","#2e7d32",8,"Answer from Web","(LLM)",["Answer using only the","web context, with URLs","and source: Web Search."])
node(580,625,230,125,"#f3e5f5","#8e24aa",9,"Rewrite Query","(LLM)",["Make the query specific,","then retry the KB (once)."])
node(1000,625,360,125,"#fbe9e7","#d84315",10,"Insufficient Evidence",None,["Both sources were weak. Say so","clearly and ask for more detail."])
node(265,625,235,125,"#e3f2fd","#1565c0",11,"Direct Answer","(LLM)",["Brief, natural reply","for greetings / small talk."])
node(1412,295,170,320,"#e0f2f1","#00897b",12,"Final Answer",None,["Delivered with the","best available info","and the source used:","","*private_kb","*web_search","*direct","*insufficient_","*evidence"])

G,R,B,P="#2e7d32","#c62828","#1565c0","#8e24aa"
arrow([(230,275),(265,275)])
arrow([(500,260),(580,260)],B); pill(540,243,"KB",B)
arrow([(810,260),(860,260)])
arrow([(1100,260),(1150,260)],G); pill(1125,243,"good",G)
arrow([(1360,260),(1497,260),(1497,295)],G)
arrow([(980,345),(980,380),(695,380),(695,415)],R); pill(840,380,"weak",R)
arrow([(810,500),(860,500)])
arrow([(1100,500),(1150,500)],G); pill(1125,483,"good",G)
arrow([(1360,500),(1412,500)],G)
arrow([(940,585),(940,605),(695,605),(695,625)],R); pill(818,605,"weak · retry left",R)
arrow([(1040,585),(1040,625)],R); pill(1100,605,"weak · no retries",R)
arrow([(580,690),(550,690),(550,325),(580,325)],P,True); pill(550,500,"retry",P)
arrow([(1360,690),(1497,690),(1497,615)],"#d84315")
arrow([(385,415),(385,625)],B); pill(385,520,"direct",B)
arrow([(500,690),(520,690),(520,805),(1497,805),(1497,695)],B)

# KB panel
rbox(40,840,820,165,"#f1f8e9","#7cb342",2,16,False,1)
T(60,865,"KNOWLEDGE BASE  (private data, built once)",11.5,"#33691e","bold")
steps=[("Documents","PDF · DOCX · TXT · MD","web pages"),("Text Splitter","Recursive chunking","1000 chars, 200 overlap"),("Embeddings","MiniLM-L6-v2 (HuggingFace)","local · free · 384-d"),("pgvector","Postgres + pgvector","(Docker Compose)")]
x=62
for i,(t,a1,a2) in enumerate(steps):
    rbox(x,885,170,105,"#fff","#9ccc65",1.5,12,False,2)
    T(x+85,912,t,11.5,"#1b1b1b","bold","center")
    T(x+85,944,a1,8,"#546e7a","normal","center")
    T(x+85,962,a2,8,"#546e7a","normal","center")
    if i<3: arrow([(x+171,937),(x+190,937)],"#7cb342",False,2)
    x+=190
# Tavily panel
rbox(890,840,260,165,"#e3f2fd","#42a5f5",2,16,False,1)
T(910,865,"WEB SEARCH TOOL",11.5,"#0d47a1","bold")
T(1020,925,"TAVILY",22,"#1565c0","bold","center")
T(1020,958,"Real-time web results and","normal",9) if False else None
T(1020,955,"Real-time web results",9.5,"#546e7a","normal","center")
T(1020,975,"and answer snippets",9.5,"#546e7a","normal","center")
# legend
rbox(1180,840,390,165,"#fff","#b0bec5",2,16,False,1)
T(1200,865,"LEGEND",11.5,"#455a64","bold")
yy=895
for c,t in [(G,"Evidence good, proceed to answer"),(R,"Evidence weak, fallback / retry"),(B,"Routing / direct conversation"),(P,"Query rewrite and retry loop (dashed)")]:
    ax.plot([1200,1250],[yy,yy],color=c,lw=3,zorder=5); T(1265,yy,t,9.5,"#37474f"); yy+=26
# goal
rbox(40,1018,1530,34,"#fff8e1","#f9a825",1.5,10,False,1)
T(805,1035,"GOAL:  answer from the private KB first.  If insufficient, search the web.  If still not enough, say so transparently.  Max 1 rewrite-and-retry to avoid loops.",10.5,"#5d4037","bold","center")

fig.savefig("architecture.png",dpi=200,facecolor=fig.get_facecolor())
