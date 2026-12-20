# Export diagrams as PNG

1. Install Graphviz for your operating system from <https://graphviz.org/download/>. On macOS with Homebrew, run `brew install graphviz`.
2. From the repository root, render all diagrams:

   ```sh
   for f in diagram/*.dot; do dot -Tpng "$f" -o "${f%.dot}.png"; done
   ```

The PNG files are saved beside their `.dot` sources. Inputs use green parallelograms, while outputs use blue ellipses.
