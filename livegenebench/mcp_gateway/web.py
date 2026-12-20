"""Bounded general-web retrieval. Current dated documents, NOT time travel.
Only admitted, extracted content crosses the public interface. Search snippets
and rejected source titles stay in organizer-only storage.
"""
from datetime import date, datetime, timezone
import hashlib
from html.parser import HTMLParser
import http.client
import ipaddress
import json
from pathlib import Path
import re
import resource
import socket
import ssl
import subprocess
import tempfile
import time
import uuid
from urllib.parse import urlsplit,urlunsplit,urljoin,parse_qs,urlencode

CUTOFF=date(2022,1,1)
PUBLICATION_YEAR_CEILING=2027  # Frozen for this 2026 diagnostic release.
MAX_BYTES=8_000_000
class Blocked(ValueError):pass

def clean_url(url):
    if not isinstance(url,str) or len(url)>4096 or any(ord(c)<33 for c in url):raise Blocked('invalid_url')
    p=urlsplit(url)
    if p.scheme not in ('https','http') or not p.hostname or p.username or p.password:raise Blocked('invalid_url')
    if p.port not in (None,443 if p.scheme=='https' else 80):raise Blocked('port_denied')
    if '%' in p.hostname or '\\' in url:raise Blocked('invalid_url')
    return urlunsplit((p.scheme,p.netloc,p.path or '/',p.query,''))

def addresses(host,port):
    values=sorted({x[4][0] for x in socket.getaddrinfo(host,port,type=socket.SOCK_STREAM)})
    if not values or any(not ipaddress.ip_address(x).is_global for x in values):raise Blocked('non_public_address')
    return values

class PinnedTLS(http.client.HTTPSConnection):
    def __init__(self,host,ip,port,proxy=None):
        super().__init__(host,port,timeout=20,context=ssl.create_default_context());self.ip=ip;self.proxy=proxy
    def connect(self):
        if self.proxy:
            p=urlsplit(self.proxy)
            tunnel=http.client.HTTPConnection(p.hostname,p.port,timeout=self.timeout)
            tunnel.set_tunnel(self.ip,self.port);tunnel.connect();sock=tunnel.sock
        else:sock=socket.create_connection((self.ip,self.port),self.timeout)
        self.sock=self._context.wrap_socket(sock,server_hostname=self.host)

class Network:
    def __init__(self,proxy=None,url_guard=None):
        if proxy:
            p=urlsplit(proxy)
            if p.hostname=='localhost' and p.port:
                proxy=f"{p.scheme}://127.0.0.1:{p.port}"
                p=urlsplit(proxy)
            if p.scheme!='http' or not p.hostname or not p.port or p.username or p.password or p.query or p.fragment or p.path not in ('','/'):
                raise ValueError('only_http_connect_proxy_without_credentials_supported')
        self.proxy=proxy;self.url_guard=url_guard
    def __call__(self,url):
        url=clean_url(url)
        history=[]
        for _ in range(6):
            if self.url_guard:self.url_guard(url)
            p=urlsplit(url);port=p.port or (443 if p.scheme=='https' else 80)
            ips=addresses(p.hostname,port)
            # The operator's CONNECT egress currently has IPv4 connectivity.
            # Every resolved address is still checked above against SSRF.
            if self.proxy:ips.sort(key=lambda ip: ':' in ip)
            if self.proxy and p.scheme=='http':
                upgraded=urlunsplit(('https',p.hostname,p.path,p.query,''))
                history.append({'url':url,'status':'https_upgrade_without_http_connection'})
                url=clean_url(upgraded)
                continue
            conn=PinnedTLS(p.hostname,ips[0],port,self.proxy) if p.scheme=='https' else http.client.HTTPConnection(ips[0],port,timeout=20)
            try:
                conn.request('GET',urlunsplit(('','',p.path,p.query,'')),headers={'Host':p.netloc,'User-Agent':'ScienceBenchTemporalGateway/0.1','Accept-Encoding':'identity','Accept':'text/html,application/pdf,application/json,application/xml,text/xml,text/plain'})
                response=conn.getresponse();headers={k.lower():v for k,v in response.getheaders()}
                history.append({'url':url,'status':response.status,'connected_ip':ips[0]})
                if response.status in (301,302,303,307,308):
                    url=clean_url(urljoin(url,headers.get('location','')))
                    continue
                if response.status!=200:raise Blocked('upstream_http_'+str(response.status))
                if headers.get('content-encoding','identity') not in ('identity',''):raise Blocked('encoded_response_not_admitted')
                started=time.monotonic();chunks=[];size=0
                while True:
                    block=response.read1(min(65536,MAX_BYTES+1-size))
                    if not block:break
                    chunks.append(block);size+=len(block)
                    if size>MAX_BYTES:raise Blocked('response_size_exceeded')
                    if time.monotonic()-started>40:raise Blocked('download_deadline')
                return {'url':url,'headers':headers,'body':b''.join(chunks),'hops':history}
            finally:conn.close()
        raise Blocked('redirect_limit')

def parsed_date(value):
    if not isinstance(value,str):return None
    m=re.search(r'(?<!\d)((?:19|20)\d{2})(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?',value)
    if not m:return None
    try:
        # Unknown precision is interpreted at the end of the interval.
        y=int(m[1]);month=int(m[2] or 12)
        import calendar
        return date(y,month,int(m[3]) if m[3] else calendar.monthrange(y,month)[1])
    except ValueError:return None

class Document(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True);self.text=[];self.title=[];self.dates=[];self.links=[];self.stack=[];self.script=[];self.ld=False;self.scopes=[];self.active=[];self.skipped=[];self.pdf_urls=[];self.dois=[];self.citation_title=None
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if tag not in ('meta','link','br','hr','img','input','source','wbr','area','base','embed','param','track','col'):self.stack.append(tag)
        if tag in ('article','blockquote') and (tag=='article' or 'abstract' in a.get('class','').lower()):
            self.scopes.append({'kind':'article_element' if tag=='article' else 'abstract_element','parts':[]})
            self.active.append((len(self.stack),len(self.scopes)-1))
        identity=a.get('class','')+' '+a.get('id','')
        if tag not in ('meta','link','br','hr','img','input') and re.search(r'(?:^|[-_ ])(?:related|recommendations?|recommended|cited-by|metrics|advert|cookie|social|comments?)(?:$|[-_ ])',identity,re.I):self.skipped.append(len(self.stack))
        if tag=='meta':
            name=(a.get('name') or a.get('property') or a.get('itemprop') or '').lower()
            if name=='citation_pdf_url':self.pdf_urls.append(a.get('content',''))
            if name=='citation_doi':self.dois.append(a.get('content',''))
            if name=='citation_title':self.citation_title=a.get('content','')
            kind='modified' if name in ('article:modified_time','datemodified','last-modified','dcterms.modified') else 'published'
            if name in ('article:published_time','citation_publication_date','citation_date','dc.date','dc.date.issued','dcterms.issued','datepublished','date','article:modified_time','datemodified','last-modified','dcterms.modified'):
                self.dates.append({'kind':kind,'value':a.get('content',''),'source':'html_meta:'+name})
        if tag=='script':self.ld=a.get('type')=='application/ld+json';self.script=[]
        if tag=='a' and a.get('href'):self.links.append(a['href'])
        if tag in ('p','div','h1','h2','h3','li','br'):
            self.text.append('\n')
            for _,i in self.active:self.scopes[i]['parts'].append('\n')
    def handle_endtag(self,tag):
        if tag=='script' and self.ld:
            try:self._json_dates(json.loads(''.join(self.script)))
            except (ValueError,RecursionError):pass
            self.ld=False
        if tag in self.stack:
            index=len(self.stack)-1-self.stack[::-1].index(tag);del self.stack[index:]
            self.active=[(depth,i) for depth,i in self.active if depth<=len(self.stack)]
            self.skipped=[depth for depth in self.skipped if depth<=len(self.stack)]
    def _json_dates(self,value):
        if isinstance(value,list):
            for item in value:self._json_dates(item)
        elif isinstance(value,dict):
            for key,item in value.items():
                if key in ('datePublished','dateModified'):self.dates.append({'kind':'modified' if key=='dateModified' else 'published','value':item,'source':'jsonld:'+key})
                elif isinstance(item,(dict,list)):self._json_dates(item)
    def handle_data(self,data):
        if 'script' in self.stack:
            if self.ld:self.script.append(data)
            return
        if self.skipped or any(t in self.stack for t in ('style','nav','footer','header','aside','noscript','svg','form')):return
        if 'title' in self.stack:self.title.append(data)
        elif 'head' not in self.stack:
            self.text.append(data)
            for _,i in self.active:self.scopes[i]['parts'].append(data)
    def extracted(self):
        # Prefer semantic document/abstract containers over current navigation,
        # recommendations, citation metrics and version-history chrome.
        for kind in ('article_element','abstract_element'):
            matches=[''.join(s['parts']) for s in self.scopes if s['kind']==kind]
            if matches:
                text=max(matches,key=len)
                if len(text.strip())>=100:return text,kind
        return ''.join(self.text),'body_without_chrome'

def pdf_extract(raw):
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(8,8));resource.setrlimit(resource.RLIMIT_FSIZE,(4_000_000,4_000_000))
        resource.setrlimit(resource.RLIMIT_AS,(512*1024**2,512*1024**2))
    with tempfile.TemporaryDirectory(prefix='sciencebench-pdf-') as temp:
        src=Path(temp)/'input.pdf';dst=Path(temp)/'text.txt';src.write_bytes(raw)
        try:
            info=subprocess.run(['pdfinfo','-isodates',str(src)],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,timeout=10,check=True,preexec_fn=limits).stdout.decode('utf-8','replace')
            subprocess.run(['pdftotext','-layout',str(src),str(dst)],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=10,check=True,preexec_fn=limits)
        except (OSError,subprocess.SubprocessError):raise Blocked('pdf_parse_failed') from None
        dates=[];title=''
        for line in info.splitlines():
            key,_,value=line.partition(':')
            if key in ('CreationDate','ModDate'):dates.append({'kind':'modified' if key=='ModDate' else 'published','source':'pdf_metadata:'+key,'value':value.strip()})
            if key=='Title':title=value.strip()
        return title,dst.read_text(errors='replace'),dates

def decide(dates,text,cutoff=CUTOFF):
    valid=[{**r,'date':parsed_date(r['value'])} for r in dates if parsed_date(r['value'])]
    if any(r['date']>=cutoff for r in valid):return False,'declared_date_at_or_after_cutoff',valid
    # PDF file creation is not a publication date. Keep it as a conservative
    # future-date veto, but never let it alone authorize delivery of a paper.
    if not any(r['kind']=='published' and not r.get('source','').startswith('pdf_metadata:') for r in valid):return False,'publication_date_unverified',valid
    # A conservative backstop, not a semantic proof: post-cutoff years in
    # extracted content require review. No current search snippet can qualify it.
    # Bibliographic pagination such as 2052–2059 is not a plausible recent
    # publication year. Keep a conservative backstop for currently possible
    # publication years (including next-year online-first dates).
    if any(cutoff.year<=int(y)<=PUBLICATION_YEAR_CEILING for y in re.findall(r'\b(20\d{2})\b',text)):
        return False,'possible_post_cutoff_content',valid
    return True,'pre_cutoff_metadata_current_content_residual_risk',valid

class Gateway:
    def __init__(self,store,network=None,search_provider=None,pdf_parser=None,source_policy=None):
        self.store=Path(store);self.store.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.network=network or Network();self.search_provider=search_provider;self.pdf_parser=pdf_parser;self.source_policy=source_policy
        self.pdf_contexts={}
    def fetch(self,url):
        requested=clean_url(url)
        response=None;doc=None;pdf_context=None
        try:
            if self.source_policy:self.source_policy.guard_url(requested)
            index_match=re.fullmatch(r'https://europepmc\.org/article/MED/(\d+)/?',requested)
            if index_match:
                pmid=index_match.group(1)
                api='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urlencode({'query':'EXT_ID:'+pmid+' AND SRC:MED','format':'json','resultType':'core','pageSize':2})
                response=self.network(api)
                if urlsplit(response['url']).hostname!='www.ebi.ac.uk':raise Blocked('article_index_origin_mismatch')
                response={**response,'backend_url':response['url'],'url':requested}
            else:response=self.network(requested)
            raw=response['body']
            if self.source_policy:
                self.source_policy.guard_url(response['url'])
                for hop in response.get('hops',[]):self.source_policy.guard_url(hop['url'])
                # Metadata may identify mirrors even when extracted prose does not.
                if not raw.startswith(b'%PDF-'):self.source_policy.guard_text(raw.decode('utf-8','replace'))
            if len(raw)>MAX_BYTES:raise Blocked('response_size_exceeded')
            mime=response['headers'].get('content-type','').split(';')[0].lower()
            if raw.startswith(b'%PDF-') or mime=='application/pdf':
                if self.pdf_parser is None:raise Blocked('isolated_pdf_parser_not_configured')
                title,text,dates=self.pdf_parser(raw);scope='pdf_extracted_text'
                pdf_context=self.pdf_contexts.get(requested) or self.pdf_contexts.get(response['url'])
                if pdf_context:
                    def words(value):return re.sub(r'[^\w]+',' ',value.casefold()).strip()
                    expected=words(pdf_context['title']);front=words(title+'\n'+text[:8000])
                    # A citation to an old work elsewhere in a new PDF is not
                    # sufficient. Bind a specific PDF link to its primary title
                    # and DOI from an already admitted article landing page.
                    if len(expected)<30 or expected not in front:raise Blocked('pdf_landing_title_mismatch')
                    if pdf_context['dois'] and not any(x.casefold() in text[:8000].casefold() for x in pdf_context['dois']):raise Blocked('pdf_landing_doi_mismatch')
                    dates=dates+[{**r,'source':'admitted_landing_page:'+pdf_context['artifact_id']} for r in pdf_context['dates']]
            elif index_match and mime=='application/json':
                data=json.loads(raw);items=data.get('resultList',{}).get('result',[])
                if len(items)!=1 or items[0].get('id')!=pmid or items[0].get('source')!='MED':raise Blocked('article_index_identity_mismatch')
                item=items[0];title=item.get('title','');abstract=item.get('abstractText','')
                if not abstract or not title:raise Blocked('article_abstract_missing')
                d=Document();d.feed(abstract);text,_=d.extracted()
                # Read only the record's own publication date. Index refresh,
                # references and search snippets cannot authorize future content.
                dates=[{'kind':'published','value':item.get('firstPublicationDate',''),'source':'EuropePMC:firstPublicationDate'}]
                scope='indexed_article_abstract_not_full_text'
                text='PMID: '+pmid+'\n'+('DOI: '+item['doi']+'\n' if item.get('doi') else '')+text
            elif mime in ('text/html','application/xhtml+xml'):
                doc=Document();doc.feed(raw.decode('utf-8','replace'));title=''.join(doc.title);text,scope=doc.extracted();dates=doc.dates
            else:raise Blocked('unsupported_or_undated_content')
            text=re.sub(r'[ \t]+',' ',text).strip()
            if self.source_policy:self.source_policy.guard_text(title+'\n'+text)
            allowed,reason,dates=decide(dates,title+"\n"+text)
            if not text:allowed,reason=False,'empty_extracted_content'
            record={'requested_url':requested,'final_url':response['url'],'hops':response.get('hops',[]),'metadata_backend_url':response.get('backend_url'),
                    'retrieved_at':datetime.now(timezone.utc).isoformat(),'sha256':hashlib.sha256(raw).hexdigest(),
                    'dates':[{**r,'date':r['date'].isoformat()} for r in dates],'allowed':allowed,'reason':reason,
                    'policy':'temporal-best-effort/2','source_policy_sha256':self.source_policy.digest() if self.source_policy else None,'cutoff_exclusive':'2022-01-01','content_sha256':hashlib.sha256(text.encode()).hexdigest()}
            aid=hashlib.sha256(json.dumps(record,sort_keys=True).encode()).hexdigest()
            dest=self.store/aid;dest.mkdir(mode=0o700)
            (dest/'raw').write_bytes(raw);(dest/'audit.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
            if not allowed:return {'status':'blocked','reason':reason,'audit_id':aid}
            public={'status':'allowed','artifact_id':aid,'url':response['url'],'title':title[:1000],'text':text[:200000],
                    'truncated':len(text)>200000,'content_scope':scope,'temporal_assurance':'best_effort_current_document_not_historical_snapshot','dates':record['dates']}
            if pdf_context:public['publication_context_artifact_id']=pdf_context['artifact_id']
            if doc is not None:
                for link in doc.pdf_urls[:5]:
                    try:
                        pdf_url=clean_url(urljoin(response['url'],link))
                        if self.source_policy:self.source_policy.guard_url(pdf_url)
                        self.pdf_contexts[pdf_url]={'artifact_id':aid,'title':doc.citation_title or title,
                                                   'dois':doc.dois,'dates':record['dates']}
                    except ValueError:continue
            (dest/'public.json').write_text(json.dumps(public,ensure_ascii=False));return public
        except Blocked as exc:
            reason=str(exc)
            availability=reason.startswith('upstream_http_') or reason in ('download_deadline','isolated_pdf_parse_failed')
            return self.failure(requested,'unavailable' if availability else 'blocked',reason,response)
        except ValueError as exc:
            if type(exc).__name__=='PolicyDenied':return self.failure(requested,'blocked',str(exc),response)
            return self.failure(requested,'unavailable','upstream_or_parse_failure',response)
        except (OSError,http.client.HTTPException,TimeoutError):return self.failure(requested,'unavailable','upstream_or_parse_failure',response)
    def failure(self,url,status,reason,response=None):
        aid=uuid.uuid4().hex;dest=self.store/aid;dest.mkdir(mode=0o700)
        record={'requested_url':url,'retrieved_at':datetime.now(timezone.utc).isoformat(),'allowed':False,'status':status,'reason':reason,'policy':'temporal-best-effort/2','cutoff_exclusive':'2022-01-01','raw_content_stored':False}
        if response and isinstance(response.get('body'),bytes) and len(response['body'])<=MAX_BYTES:
            (dest/'raw').write_bytes(response['body'])
            record.update(raw_content_stored=True,sha256=hashlib.sha256(response['body']).hexdigest(),final_url=response.get('url'),hops=response.get('hops',[]))
        (dest/'audit.json').write_text(json.dumps(record,ensure_ascii=False,indent=2))
        return {'status':status,'reason':reason,'audit_id':aid}
    def search(self,query,limit=5):
        if not isinstance(query,str) or not 1<=len(query)<=500 or type(limit) is not int or not 1<=limit<=10:raise Blocked('invalid_query')
        if self.source_policy:
            try:self.source_policy.guard_capability('search');self.source_policy.guard_text(query)
            except ValueError:return {'status':'blocked','reason':'external_request_not_admitted','results':[]}
        if self.search_provider is None:return {'status':'unavailable','reason':'search_provider_not_configured','results':[]}
        try:urls=self.search_provider(query,min(max(10,2*limit),20))
        except Exception:return {'status':'unavailable','reason':'search_provider_unavailable','results':[]}
        results=[];blocked=unavailable=0;seen=set()
        for url in urls[:20]:
            if url in seen:continue
            seen.add(url)
            try:result=self.fetch(url)
            except Blocked:blocked+=1;continue
            if result['status']=='allowed':results.append(result)
            elif result['status']=='blocked':blocked+=1
            else:unavailable+=1
            if len(results)>=limit:break
        return {'status':'unavailable' if not results and unavailable and not blocked else 'ok','results':results,'blocked_count':blocked,'unavailable_count':unavailable,
                'coverage':'bounded_search_candidates_not_exhaustive','snippets':'generated_only_from_admitted_document_text'}

class DuckDuckGoDiscovery:
    """Optional no-key discovery. Provider snippets NEVER leave this function.
    Its current ranking is a disclosed temporal limitation. Bot challenges are
    availability failures, not scientific zero-result evidence.
    """
    def __init__(self,network=None):self.network=network or Network()
    def __call__(self,query,limit):
        response=self.network('https://html.duckduckgo.com/html/?'+urlencode({'q':query+' before:2022-01-01'}))
        doc=Document();doc.feed(response['body'].decode('utf-8','replace'));urls=[]
        for href in doc.links:
            parsed=urlsplit(urljoin(response['url'],href));wrapped=parse_qs(parsed.query).get('uddg')
            if wrapped:urls.append(wrapped[0])
            elif parsed.hostname and not parsed.hostname.endswith('duckduckgo.com') and parsed.scheme in ('http','https'):urls.append(parsed.geturl())
        if not urls:raise Blocked('discovery_empty_or_challenged')
        return list(dict.fromkeys(urls))[:limit]

class BingRSSDiscovery:
    """Public RSS discovery only. Do not return RSS snippets/titles to agents."""
    def __init__(self,network=None):self.network=network or Network()
    def __call__(self,query,limit):
        import xml.etree.ElementTree as ET
        response=self.network('https://www.bing.com/search?'+urlencode({'q':query+' before:2022-01-01','format':'rss'}))
        root=ET.fromstring(response['body']);urls=[]
        terms={t.casefold() for t in re.findall(r'[A-Za-z0-9]+',query) if len(t)>=3}
        terms-={'the','and','for','with','from','study','studies','association','analysis','human','gene','genes','disease','before','2022','2021'}
        for item in root.findall('./channel/item'):
            # Discovery relevance only. RSS text remains private and cannot be cited.
            text=' '.join(item.findtext(k,'') for k in ('title','description'))
            words={t.casefold() for t in re.findall(r'[A-Za-z0-9]+',text)}
            url=item.findtext('link')
            if url and terms.intersection(words):urls.append(url)
        if not urls:raise Blocked('discovery_empty_or_challenged')
        return list(dict.fromkeys(urls))[:limit]

class CrossrefDiscovery:
    """Additional scholarly discovery. Metadata stays private until page admission."""
    def __init__(self,network=None):self.network=network or Network()
    def __call__(self,query,limit):
        url='https://api.crossref.org/works?'+urlencode({'query.bibliographic':query,'rows':min(limit,20),'filter':'until-pub-date:2021-12-31,type:journal-article','select':'URL,link'})
        response=self.network(url);data=json.loads(response['body']);urls=[]
        for item in data.get('message',{}).get('items',[]):
            if isinstance(item.get('URL'),str):urls.append(item['URL'])
        if not urls:raise Blocked('discovery_empty_or_challenged')
        return list(dict.fromkeys(urls))[:limit]

class CachedDiscovery:
    """Round-scoped shared query cache. Changing provider policy needs new dir.
    Provider errors are not cached as empty scientific search results.
    """
    def __init__(self,store,providers=None):
        self.store=Path(store);self.store.mkdir(parents=True,exist_ok=True,mode=0o700)
        self.providers=providers if providers is not None else [BingRSSDiscovery(),DuckDuckGoDiscovery()]
    def __call__(self,query,limit):
        import fcntl
        key=hashlib.sha256(json.dumps([query,limit,'discovery-query/3',[type(p).__name__ for p in self.providers]]).encode()).hexdigest()
        path=self.store/(key+'.json')
        with (self.store/(key+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if path.exists():return json.loads(path.read_text())['candidate_urls']
            failures=[];urls=[];providers=[]
            for provider in self.providers:
                try:
                    found=provider(query,limit);providers.append(type(provider).__name__)
                    # Interleave providers so one source cannot consume all
                    # bounded candidates before a scholarly fallback is tried.
                    urls.append(list(dict.fromkeys(found)))
                except Exception as exc:failures.append({'provider':type(provider).__name__,'error_type':type(exc).__name__,'reason':str(exc)[:160]})
            if not urls:raise Blocked('all_discovery_providers_unavailable')
            merged=[]
            for i in range(max(map(len,urls))):
                for group in urls:
                    if i<len(group) and group[i] not in merged:merged.append(group[i])
            merged=merged[:limit]
            record={'query':query,'candidate_urls':merged,'providers':providers,
                    'retrieved_at':datetime.now(timezone.utc).isoformat(),'prior_failures':failures,
                    'temporal_limit':'current_search_ranking; candidates_not_public_until_document_admission'}
            temp=path.with_suffix('.tmp');temp.write_text(json.dumps(record,indent=2));temp.replace(path);return merged


class EuropePMCDiscovery:
    """Curated article discovery; only separately admitted dated abstracts are public."""
    def __init__(self,network=None):self.network=network or Network()
    def __call__(self,query,limit):
        escaped=re.sub(r'([+\-!(){}\[\]^"~*?:\\/])',r'\\\1',query)
        scoped='('+escaped+') AND FIRST_PDATE:[* TO 2021-12-31] AND SRC:MED'
        url='https://www.ebi.ac.uk/europepmc/webservices/rest/search?'+urlencode({'query':scoped,'format':'json','pageSize':min(limit,20),'resultType':'lite'})
        response=self.network(url);data=json.loads(response['body']);urls=[]
        for item in data.get('resultList',{}).get('result',[]):
            if item.get('source')=='MED' and re.fullmatch(r'\d+',str(item.get('id',''))):
                urls.append('https://europepmc.org/article/MED/'+str(item['id']))
        if not urls:raise Blocked('discovery_empty_or_challenged')
        return list(dict.fromkeys(urls))[:limit]
