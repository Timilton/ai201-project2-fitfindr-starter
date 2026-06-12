"""Run all three stages: songs -> sources -> analyze."""
import songs
import sources
import analyze

if __name__ == "__main__":
    print("=== 1. SONGS (pandas) ===")
    songs.main()
    print("\n=== 2. SOURCES (Groq + BeautifulSoup) ===")
    sources.main()
    print("\n=== 3. ANALYZE (numpy) ===")
    analyze.main()
