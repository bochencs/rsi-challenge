"""Fixed, label-free lexical and selected-evidence state features (32 dimensions)."""
import re,math
import numpy as np
TOKEN=re.compile(r"[A-Za-z0-9]+")
STOP=frozenset('a an the of to in on at for from and or is was were are by with as that which who what when where how did does do has have had be it its this these those'.split())
NAMES=['query_coverage','sentence_coverage','query_jaccard','title_query_coverage','title_sentence_coverage','query_bigram_coverage','log_tokens','budget_fraction','sentence_position','first_sentence','numeric_query_coverage','capital_query_coverage','article_query_coverage','title_length','question_is_who','question_is_when','question_is_where','question_is_comparison','question_is_which','question_is_how','sentence_has_year','sentence_title_fraction','sentence_count_article','sentence_chars','selected_same_article','selected_article_count','selected_max_jaccard','selected_title_in_text','selected_text_in_title','uncovered_query_fraction','selected_fraction','remaining_budget_fraction']
def terms(s):return set(x.lower() for x in TOKEN.findall(s) if x.lower() not in STOP)
def divide(a,b):return a/max(1,b)
def prepare(record):
 q=terms(record['question']);rawq=TOKEN.findall(record['question']);qb=set(zip([s.lower() for s in rawq],[s.lower() for s in rawq][1:]));qn={x for x in q if x.isdigit()};qc={x.lower() for x in rawq if x[:1].isupper()}
 rows=[]
 for a,(title,sents) in enumerate(zip(record['context']['title'],record['context']['sentences'])):
  tt=terms(title);whole=terms(' '.join(sents))
  for j,text in enumerate(sents):
   tok=terms(text);raw=TOKEN.findall(text);bi=set(zip([s.lower() for s in raw],[s.lower() for s in raw][1:]));nt=len(text.split());ov=len(tok&q)
   low=record['question'].lower()
   base=[divide(ov,len(q)),divide(ov,len(tok)),divide(ov,len(q|tok)),divide(len(tt&q),len(q)),divide(len(tt&tok),len(tt)),divide(len(qb&bi),len(qb)),math.log1p(nt)/10,nt/160,j/max(1,len(sents)-1),float(j==0),divide(len(qn&tok),len(qn)),divide(len(qc&tok),len(qc)),divide(len(whole&q),len(q)),len(tt)/20,float(low.startswith('who')),float(low.startswith('when')),float(low.startswith('where')),float(any(x in low for x in [' first',' older',' younger',' both',' earlier',' more ',' same '])),float(low.startswith('which')),float(low.startswith('how')),float(bool(re.search(r'\b(?:18|19|20)\d\d\b',text))),divide(len(tt&tok),len(tok)),len(sents)/30,len(text)/1000]
   rows.append({'title':title,'sentence_id':j,'article':a,'text':text,'tokens':tok,'title_tokens':tt,'cost':nt,'base':base})
 return {'rows':rows,'query_tokens':q}
def features(prepared,selected):
 rows=prepared['rows'];chosen=[rows[i] for i in selected];used=set().union(*(r['tokens'] for r in chosen)) if chosen else set();cost=sum(r['cost'] for r in chosen);q=prepared['query_tokens'];out=[]
 for r in rows:
  ss=[x for x in chosen if x['article']==r['article']]
  dynamic=[float(bool(ss)),len(ss)/4,max([divide(len(r['tokens']&x['tokens']),len(r['tokens']|x['tokens'])) for x in chosen] or [0]),max([divide(len(r['title_tokens']&x['tokens']),len(r['title_tokens'])) for x in chosen] or [0]),max([divide(len(r['tokens']&x['title_tokens']),len(x['title_tokens'])) for x in chosen] or [0]),divide(len((q-used)&r['tokens']),len(q-used)),len(chosen)/4,(160-cost)/160]
  out.append(r['base']+dynamic)
 return np.asarray(out,dtype=np.float64)
