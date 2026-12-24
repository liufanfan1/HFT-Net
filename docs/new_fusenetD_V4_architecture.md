# `new_fusenetD_V4` Network Architecture

This diagram is organized as a parallel dual-branch framework with hierarchical cross-modal interaction, followed by unified global refinement and reconstruction.

## Mermaid Diagram

```mermaid
flowchart LR
    VI[Visible Image] --> Y[Y-Channel Extraction]
    IR[Infrared Image] --> I0[Infrared Input]

    subgraph P["Parallel Modality-Specific Encoding"]
        direction TB

        subgraph VB["Visible Branch"]
            direction LR
            Y --> VS[Modality-Specific Stem]
            VS --> V1[Texture-Preserving Encoder Level 1]
            V1 --> V2[Texture-Preserving Encoder Level 2]
            V2 --> V3[Texture-Preserving Encoder Level 3]
        end

        subgraph IB["Infrared Branch"]
            direction LR
            I0 --> IS[Modality-Specific Stem]
            IS --> I1[Saliency-Oriented Encoder Level 1]
            I1 --> I2[Saliency-Oriented Encoder Level 2]
            I2 --> I3[Saliency-Oriented Encoder Level 3]
        end
    end

    V1 <--> H1[Hierarchical Interaction and Selection L1]
    I1 <--> H1

    V2 <--> H2[Hierarchical Interaction and Selection L2]
    I2 <--> H2

    V3 <--> H3[Hierarchical Interaction and Selection L3]
    I3 <--> H3

    V3 --> VA[Visible Multi-Level Aggregation]
    V2 --> VA
    V1 --> VA
    H3 --> VA

    I3 --> IA[Infrared Multi-Level Aggregation]
    I2 --> IA
    I1 --> IA
    H3 --> IA

    VA --> VC[Progressive Compression]
    IA --> IC[Progressive Compression]

    VC --> T[Transformer-Based Global Refinement]
    IC --> T

    T --> GE[Global Feature Enhancement]

    VA --> GP[Global-Local Feature Preparation]
    IA --> GP
    GE --> GP

    GP --> D[Global-Local Collaborative Decoder]
    D --> FF[Feature Fusion]
    FF --> RH[Reconstruction Head]
    RH --> FO[Fused Image]
```

## Figure Caption

Overall architecture of `new_fusenetD_V4`. The network adopts a parallel dual-branch design for visible and infrared modalities. During hierarchical encoding, cross-modal interaction and adaptive selection are performed at multiple levels to enhance complementary information exchange. The aggregated features are then refined through transformer-based global context modeling and decoded collaboratively to reconstruct the final fused image.

## Drawing Notes

- The two main branches should be drawn in parallel rather than as a serial pipeline.
- The three interaction modules should be placed horizontally between the visible and infrared branches.
- The transformer module belongs to the unified back-end after feature aggregation, not to either single branch.
- The decoder should be shown as jointly receiving global refined features and branch-wise aggregated features.
