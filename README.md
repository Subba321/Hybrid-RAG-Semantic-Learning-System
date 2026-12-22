"""CLI entry point for simple-rag: hybrid RAG + semantic learning system + evaluation."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

PROJECT_DIR = Path(__file__).resolve().parent

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
except ModuleNotFoundError:
    _venv_dir = PROJECT_DIR / ".venv"
    _venv_python = _venv_dir / "Scripts" / "python.exe"
    if not _venv_python.exists():
        _venv_python = _venv_dir / "bin" / "python"
    if (
        __name__ == "__main__"
        and _venv_python.exists()
        and os.environ.get("_SIMPLE_RAG_REEXEC") != "1"
        and Path(sys.prefix).resolve() != _venv_dir.resolve()
    ):
        raise SystemExit(
            subprocess.call(
                [str(_venv_python), str(Path(__file__).resolve()), *sys.argv[1:]],
                env={**os.environ, "_SIMPLE_RAG_REEXEC": "1"},
            )
        )
    raise

from evals import evaluate_pipeline, evaluate_semantic_learning_loop, load_eval_dataset, print_comparison_table, print_single_report, run_comparison
from rag_engine import PipelineConfig, RAGPipeline

console = Console()


def _build_pipeline(args: argparse.Namespace) -> RAGPipeline:
    knowledge = Path(args.knowledge)
    if not knowledge.is_absolute():
        knowledge = PROJECT_DIR / knowledge
    config = PipelineConfig(
        knowledge_path=str(knowledge),
        chunk_strategy=args.chunk_strategy,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        retrieval_mode=args.retrieval_mode,
        top_k=args.top_k,
        use_mmr=args.mmr,
        min_confidence=args.min_confidence,
        generation_backend=args.backend,
        llm_model=args.model,
        cache_dir=str(PROJECT_DIR / ".rag_cache"),
        memory_path=str(PROJECT_DIR / ".rag_cache" / "learning_memory.json"),
    )
    return RAGPipeline(config)


def _display_response(response) -> None:
    score_table = Table(title="Retrieved Chunks", show_lines=False)
    score_table.add_column("Rank", justify="right", style="cyan")
    score_table.add_column("Chunk", justify="right")
    score_table.add_column("Section", style="magenta")
    score_table.add_column("Score", justify="right")
    score_table.add_column("Dense", justify="right")
    score_table.add_column("BM25", justify="right")
    score_table.add_column("Boost", justify="right")
    score_table.add_column("Matched Terms")

    for r in response.results:
        score_table.add_row(
            str(r.rank),
            str(r.chunk.id),
            r.chunk.section,
            f"{r.score:.4f}",
            f"{r.dense_score:.4f}",
            f"{r.bm25_score:.2f}",
            f"{r.feedback_boost:+.2f}" if r.feedback_boost else "0.00",
            ", ".join(r.matched_terms) or "—",
        )
    console.print(score_table)

    status = "[red]ABSTAINED (low confidence)[/red]" if response.answer.abstained else "[green]GROUNDED ANSWER[/green]"
    title = f"{status} | backend={response.answer.backend} ({response.answer.model}) | top_dense={response.top_dense_score:.4f}"
    console.print(Panel(response.answer.text, title=title, border_style="green" if not response.answer.abstained else "red"))

    if response.related_chunks:
        rel_str = ", ".join(
            f"{item['section']} (Chunk {item['chunk_id']}, sim={item['similarity']:.3f})"
            for item in response.related_chunks
        )
        console.print(f"[cyan]Related sections:[/cyan] {rel_str}")

    if response.similar_learned_qa:
        console.print("[cyan]Similar learned Q&A from memory:[/cyan]")
        for qa in response.similar_learned_qa:
            console.print(f"  - Q: {qa['question']} (sim={qa['similarity']:.3f})")

    console.print(
        f"[dim]Timing: retrieval={response.retrieval_ms:.1f}ms | generation={response.generation_ms:.1f}ms[/dim]"
    )


def _cmd_ask(pipeline: RAGPipeline, query: str) -> None:
    response = pipeline.ask(query, log_weak=True)
    _display_response(response)


def _cmd_graph(pipeline: RAGPipeline) -> None:
    table = Table(title="Semantic Concept Graph")
    table.add_column("Chunk", justify="right", style="cyan")
    table.add_column("Section", style="magenta")
    table.add_column("Words", justify="right")
    table.add_column("Key Concepts (TF-IDF)")
    table.add_column("Nearest Related Sections")

    for node in pipeline.concept_graph.overview():
        rel = ", ".join(f"{r['section']} ({r['similarity']:.2f})" for r in node["related"])
        table.add_row(
            str(node["chunk_id"]),
            node["section"],
            str(node["words"]),
            ", ".join(node["keywords"]),
            rel,
        )
    console.print(table)

    bridges = pipeline.concept_graph.find_bridges(top_k=5)
    if bridges:
        bt = Table(title="Strongest Cross-Section Semantic Bridges")
        bt.add_column("From", style="cyan")
        bt.add_column("To", style="magenta")
        bt.add_column("Similarity", justify="right")
        bt.add_column("Shared Terms")
        for b in bridges:
            bt.add_row(
                f"{b['source_section']} (#{b['source_chunk_id']})",
                f"{b['target_section']} (#{b['target_chunk_id']})",
                f"{b['similarity']:.4f}",
                ", ".join(b["shared_keywords"]) or "—",
            )
        console.print(bt)


def _cmd_study(pipeline: RAGPipeline, max_cards: int = 5, interactive: bool = False) -> None:
    cards = pipeline.study_coach.generate_flashcards(max_cards=max_cards)
    if not cards:
        console.print("[yellow]No flashcards could be generated from the knowledge base.[/yellow]")
        return

    for card in cards:
        console.print(
            Panel(
                f"[bold]{card['question']}[/bold]\n"
                f"[dim]Hints: {', '.join(card['hint_keywords'])} | Related: {', '.join(card['related_sections'])}[/dim]",
                title=f"Flashcard {card['card_id']}/{len(cards)} — {card['section']} (Chunk {card['chunk_id']})",
                border_style="cyan",
            )
        )
        if interactive:
            user_answer = input("Your answer (or 'q' to quit): ").strip()
            if user_answer.lower() in ("q", "quit", "exit"):
                break
            if not user_answer:
                console.print(f"[dim]Reference: {card['answer']}[/dim]\n")
                continue
            eval_res = pipeline.study_coach.evaluate_answer(card, user_answer)
            console.print(
                f"  Score: [bold]{eval_res.combined_score:.2f}[/bold] "
                f"(semantic={eval_res.semantic_similarity:.2f}, concepts={eval_res.keyword_coverage:.2f}) "
                f"— [cyan]{eval_res.verdict}[/cyan]"
            )
            if eval_res.matched_concepts:
                console.print(f"  [green]Covered:[/green] {', '.join(eval_res.matched_concepts)}")
            if eval_res.missing_concepts:
                console.print(f"  [yellow]Review:[/yellow] {', '.join(eval_res.missing_concepts)}")
            console.print(f"  [dim]Reference: {eval_res.reference_excerpt}[/dim]\n")
        else:
            console.print(f"  [green]Answer:[/green] {card['answer']}\n")


def _cmd_chat(pipeline: RAGPipeline) -> None:
    console.print(
        Panel(
            "Ask questions about your knowledge base.\n"
            "Commands: [bold]+<chunk_id>[/bold] mark helpful | [bold]-<chunk_id>[/bold] mark unhelpful | "
            "[bold]/save[/bold] remember last Q&A | [bold]/graph[/bold] concept map | "
            "[bold]/memory[/bold] stats | [bold]/quit[/bold] exit",
            title="Interactive RAG + Semantic Learning Session",
            border_style="cyan",
        )
    )
    last_response = None
    while True:
        try:
            user_input = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_input:
            continue
        if user_input.lower() in ("/quit", "/exit", "exit", "quit"):
            break
        if user_input == "/graph":
            _cmd_graph(pipeline)
            continue
        if user_input == "/memory":
            console.print(pipeline.memory.summary())
            continue
        if user_input == "/save" and last_response is not None:
            q_emb = pipeline.embed_texts([last_response.query])[0]
            pipeline.memory.record_qa(
                question=last_response.query,
                answer=last_response.answer.text,
                citations=last_response.answer.citations,
                confidence=last_response.top_dense_score,
                query_embedding=q_emb,
            )
            console.print("[green]Saved last Q&A to semantic learning memory.[/green]")
            continue
        if user_input[0] in ("+", "-") and user_input[1:].isdigit() and last_response is not None:
            helpful = user_input[0] == "+"
            chunk_id = int(user_input[1:])
            try:
                pipeline.record_feedback(last_response.query, chunk_id, helpful=helpful)
                label = "helpful" if helpful else "unhelpful"
                console.print(f"[green]Recorded '{label}' feedback for Chunk {chunk_id}.[/green]")
            except ValueError as exc:
                console.print(f"[red]{exc}[/red]")
            continue

        last_response = pipeline.ask(user_input, log_weak=True)
        _display_response(last_response)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Enhanced hybrid RAG and semantic learning CLI")
    parser.add_argument("--knowledge", default="knowledge.txt", help="Knowledge file or directory path")
    parser.add_argument("--chunk-strategy", default="section", choices=["fixed", "recursive", "section", "semantic"])
    parser.add_argument("--chunk-size", type=int, default=1350)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--retrieval-mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mmr", action="store_true", help="Use MMR diversity reranking")
    parser.add_argument("--min-confidence", type=float, default=0.20)
    parser.add_argument("--backend", default="auto", choices=["auto", "local", "openai"])
    parser.add_argument("--model", default="gpt-5-mini", help="OpenAI model name when OPENAI_API_KEY is set")

    subparsers = parser.add_subparsers(dest="command")

    ask_parser = subparsers.add_parser("ask", help="Ask a single question")
    ask_parser.add_argument("query", help="Question to answer")

    eval_parser = subparsers.add_parser("eval", help="Run evaluation suite")
    eval_parser.add_argument("--dataset", default="eval_dataset.json")
    eval_parser.add_argument("--compare", action="store_true")

    subparsers.add_parser("graph", help="Show semantic concept graph and cross-section bridges")

    study_parser = subparsers.add_parser("study", help="Active-recall flashcards & semantic answer grading")
    study_parser.add_argument("--max-cards", type=int, default=5)
    study_parser.add_argument("--interactive", action="store_true")

    subparsers.add_parser("chat", help="Interactive Q&A with live semantic feedback learning")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipeline = _build_pipeline(args)

    if args.command == "ask":
        _cmd_ask(pipeline, args.query)
    elif args.command == "eval":
        dataset_path = Path(args.dataset)
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_DIR / dataset_path
        if args.compare:
            reports = run_comparison(
                knowledge_path=pipeline.config.knowledge_path,
                dataset_path=str(dataset_path),
                k=args.top_k,
                min_confidence=args.min_confidence,
                backend="local" if args.backend == "auto" else args.backend,
            )
            print_comparison_table(reports, k=args.top_k)
        else:
            report = evaluate_pipeline(pipeline, load_eval_dataset(dataset_path), k=args.top_k)
            print_single_report(report)
            fb = evaluate_semantic_learning_loop(pipeline)
            console.print(
                f"\n[bold cyan]Semantic Learning Feedback Loop:[/bold cyan] "
                f"score {fb['score_before']:.4f} -> {fb['score_after']:.4f} (improved={fb['improved']})"
            )
    elif args.command == "graph":
        _cmd_graph(pipeline)
    elif args.command == "study":
        _cmd_study(pipeline, max_cards=args.max_cards, interactive=args.interactive)
    elif args.command == "chat":
        _cmd_chat(pipeline)
    else:
        # Default run when invoked as `python rag.py`: show concise eval + sample query
        console.print(
            f"[bold cyan]simple-rag[/bold cyan] | strategy={pipeline.config.chunk_strategy} | "
            f"mode={pipeline.config.retrieval_mode} | chunks={len(pipeline.chunks)} | "
            f"cache_hit={pipeline.cache_hit}"
        )
        dataset_path = PROJECT_DIR / "eval_dataset.json"
        if dataset_path.exists():
            report = evaluate_pipeline(pipeline, load_eval_dataset(dataset_path), k=args.top_k)
            print_single_report(report)
        console.print("\n[bold]Sample Query:[/bold] What is Kaizen?")
        _cmd_ask(pipeline, "What is Kaizen?")
    return 0


if __name__ == "__main__":
    sys.exit(main())
