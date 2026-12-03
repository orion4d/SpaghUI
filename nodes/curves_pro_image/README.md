# Apply Pro Curves

The node shows its input image with Original and Modified views. Adjusting a
connected Curves Pro point updates the Modified view during the drag. Changes
are saved to the workflow on release and support undo.

A connected Load Image appears immediately. An image produced by upstream
processing is captured during the first normal execution and reused by live
edits. Live edits do not enqueue or execute the upstream graph.

The browser preview uses the same channel/RGB lookup tables as the native
operation, preserves alpha and is limited to 1024 pixels on its longest side.
Normal workflow execution still processes the full image and retains the mask
and log outputs.

The browser implementation is contained in web/. The input-preview route and
normal-execution snapshot belong to this node package.
