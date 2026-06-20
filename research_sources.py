import arxiv  # search academic papers
import wikipedia  # search Wikipedia articles
from langchain_core.documents import Document  # wraps text + metadata into one object
from typing import List  # type hints


def search_arxiv(query: str, max_results: int = 2) -> List[Document]:
    query = query.replace('"','')  # remove quotes that break arXiv search
    # searches arXiv for academic papers related to the query
    try:
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance  # most relevant papers first
        )
        
        arxiv_docs = []
        for result in client.results(search):
            
            # combine paper details into one readable content block
            content = f"""
            Title: {result.title}
            Authors: {', '.join(author.name for author in result.authors)}
            Published: {result.published.strftime('%Y-%m-%d')}
            Abstract: {result.summary}
            Link: {result.entry_id}
            """
            
            arxiv_docs.append(Document(
                page_content=content,
                metadata={"source": "arXiv", "title": result.title}
            ))
            
        print(f"📚 Found {len(arxiv_docs)} arXiv papers")
        return arxiv_docs
    
    except Exception as e:
        print(f"arXiv search error: {e}")
        return []


def search_wikipedia(query: str, max_results: int = 2) -> List[Document]:
    query = query.replace('"','')  # remove quotes that break Wikipedia search
    # searches Wikipedia for articles related to the query
    try:
        page_titles = wikipedia.search(query, results=max_results)  # find relevant page titles
        
        wiki_docs = []
        for title in page_titles:
            try:
                page = wikipedia.page(title)  # get the full page
                content = page.content[:2000]  # take first 2000 characters only
                
                wiki_docs.append(Document(
                    page_content=content,
                    metadata={"source": "Wikipedia", "title": title}
                ))
                
            except (wikipedia.exceptions.DisambiguationError, 
                    wikipedia.exceptions.PageError):
                continue  # skip pages that are ambiguous or don't exist
        
        print(f"📖 Found {len(wiki_docs)} Wikipedia articles")
        return wiki_docs
    
    except Exception as e:
        print(f"Wikipedia search error: {e}")
        return []


def get_research_context(query: str) -> str:
    # combines arXiv and Wikipedia results into one context string
    # this is what we will pass to the LLM as additional context
    
    print(f"\n🔬 Searching research sources for: {query}")
    
    arxiv_docs = search_arxiv(query)      # search academic papers
    wiki_docs = search_wikipedia(query)   # search Wikipedia
    
    all_docs = arxiv_docs + wiki_docs     # combine both sources
    
    if not all_docs:
        return ""  # nothing found
    
    # format all results into one readable string
    context_parts = []
    for doc in all_docs:
        source = doc.metadata.get("source", "Unknown")
        title = doc.metadata.get("title", "Unknown")
        context_parts.append(f"**{source} - {title}**:\n{doc.page_content}")
    
    return "\n\n".join(context_parts)  # join all with blank lines between