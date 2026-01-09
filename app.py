import gradio as gr
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
import os
import random

# loading the stuff
print("loading model...")

if not os.path.exists('model_output_v2'):
    raise FileNotFoundError("run the notebook first!! files missing")

# load data
d=pd.read_csv("processed_text.csv")

# helper to fix col names
def getcol(poss,cols):
    l=[c.lower() for c in cols]
    for p in poss:
        if p.lower() in l:
            return cols[l.index(p.lower())]
    return None

uc=getcol(['User_id', 'user_id', 'user', 'userid', 'reviewerID'], d.columns)
bc=getcol(['Id', 'book_id', 'bookid', 'asin', 'isbn'], d.columns)
tc=getcol(['Title', 'title', 'book_title'], d.columns)

d['user_id']=d[uc].astype(str)
d['book_id']=d[bc].astype(str)
d['title']=d[tc].astype(str) if tc else "Unknown"

# drop dupes
mdf=d.drop_duplicates(subset=['book_id']).set_index('book_id')

# load embs
i_emb=np.load('model_output_v2/item_embeddings.npy')
u_emb=np.load('model_output_v2/user_embeddings.npy')

# load torch weights 
try:
    chk=torch.load('model_output_v2/rec_model.pth',map_location='cpu',weights_only=False)
except:
    print("trying fallback load")
    chk=torch.load('model_output_v2/rec_model.pth',map_location='cpu',weights_only=False)

u_enc=LabelEncoder()
u_enc.classes_=chk['user_encoder_classes']

i_enc=LabelEncoder()
i_enc.classes_=chk['item_encoder_classes']

print("loaded ok")

def get_hist(uid):
    if uid not in d['user_id'].values:
        return "user not found",[]
    
    # get last 5
    htits=d[d['user_id']==uid]['title'].unique()[-5:]
    return "\n".join([f"- {t}" for t in htits])

def get_recs(uid):
    if uid not in d['user_id'].values:
        return "user missing"
    
    try:
        if uid not in u_enc.classes_:
            return "id not in encoder"
            
        u_idx=u_enc.transform([uid])[0]
        uvec=u_emb[u_idx]
        
        # dot prod
        sc=i_emb @ uvec
        
        # hide history
        h_bids=d[d['user_id']==uid]['book_id'].values
        h_idxs=[]
        for b in h_bids:
            if b in i_enc.classes_:
                h_idxs.append(i_enc.transform([b])[0])
        
        sc[h_idxs]=-np.inf
        
        # sort
        top=np.argsort(-sc)[:50] 
        
        # filter
        seen=set(d[d['user_id']==uid]['title'].unique())
        res=[]
        
        for i in top:
            bid=i_enc.inverse_transform([i])[0]
            if bid in mdf.index:
                row=mdf.loc[bid]
                if isinstance(row,pd.DataFrame): row=row.iloc[0]
                
                t=row['title']
                if t not in seen:
                    res.append(t)
                    seen.add(t)
            
            if len(res)>=5: break
            
        if not res: return "no recs found"
        return "\n".join([f"- {t}" for t in res])

    except Exception as e:
        return f"err: {str(e)}"

def lookalike(btitle):
    match=d[d['title']==btitle]
    if match.empty:
        return "book not in db"
    
    bid=match['book_id'].iloc[0]
    
    if bid not in i_enc.classes_:
        return "no embedding for this"
        
    idx=i_enc.transform([bid])[0]
    ivec=i_emb[idx]
    
    s=i_emb @ ivec
    s[idx]=-np.inf 
    
    tops=np.argsort(-s)[:20]
    
    out=[]
    done=set([btitle])
    
    for i in tops:
        tout=i_enc.inverse_transform([i])[0]
        row=mdf.loc[tout]
        if isinstance(row,pd.DataFrame): row=row.iloc[0]
        tt=row['title']
        
        if tt not in done:
            out.append(tt)
            done.add(tt)
            
        if len(out)>=5: break
        
    return "\n".join([f"- {t}" for t in out])

def get_rnd():
    alls=d['title'].unique().tolist()
    return random.choice(alls)

# ui setup
valid=d['user_id'].value_counts()
s_users=valid[valid>4].index.tolist()[:100]
s_users=sorted(s_users)

with gr.Blocks(title="Book Rec Engine", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Book Recommendation Engine")
    gr.Markdown("_Powered by Graph Neural Networks & Two-Tower Transformers_")
    
    with gr.Tab("User Recommendations"):
        with gr.Row():
            with gr.Column():
                udd=gr.Dropdown(choices=s_users, label="Select User ID", value=s_users[0] if s_users else None)
                brec=gr.Button("Get Recommendations", variant="primary")
            
            with gr.Column():
                gr.Markdown("### User History")
                hbox=gr.Textbox(label="Last 5 Books Read", lines=5, interactive=False)
                
                gr.Markdown("### Recommended for User")
                rbox=gr.Textbox(label="Top Recommendations", lines=5, interactive=False)
        
        udd.change(fn=get_hist, inputs=udd, outputs=hbox)
        brec.click(fn=get_recs, inputs=udd, outputs=rbox)

    with gr.Tab("Find Similar Books"):
        with gr.Row():
            with gr.Column():
                binp=gr.Textbox(label="Enter Book Title", placeholder="e.g. Harry Potter")
                with gr.Row():
                    bsim=gr.Button("Find Similar", variant="primary")
                    brnd=gr.Button("Random Book", variant="secondary")
            
            with gr.Column():
                sout=gr.Textbox(label="Similar Books", lines=10, interactive=False)
        
        bsim.click(fn=lookalike, inputs=binp, outputs=sout)
        brnd.click(fn=get_rnd, outputs=binp)

if __name__ == "__main__":
    demo.launch()
