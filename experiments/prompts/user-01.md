
<cognitive_recruitment>
[FR-201 | SituationRecruitment]
    [Target]
        [FR-202 | Situation]
            [Brief]
			    [FR-203 | Observation] I am reading a short text about a project.
</cognitive_recruitment>
````

````
<cognitive_recruitment>
[FR-211 | TaskRecruitment]
    [Target]
        [FR-212 | CognitiveTask, Name=DiscourseUnderstanding]
            [Objective] Establish a grounded understanding of the discourse.
            [Policy]
                - Interpret the text in its linguistic and contextual setting.
                - Preserve attribution, semantic scope, and epistemic status.
                - Distinguish conveyed meaning from independently established facts.
            [Outcome]
                - A structured representation of the interpreted discourse.
    [Triggers]
        [FR-213 | Observation] I am reading the following text:
            ```text
            项目组周一收到通知，方案A尚未获批。王宁认为李明相信方案A已经获批。王宁希望下周能够实施方案A，但尚未决定是否参与实施。
            ```
    [Expectations]
        - A segmentation of the text into meaningful discourse units.
        - Semantic relationships among the discourse units.
        - An integrated representation of the overall discourse meaning and structure.
</cognitive_recruitment>
````

````
<cognitive_recruitment>
[FR-221 | OperationRecruitment]
    [Target]
		[FR-224 | CognitiveOperation, Name=EstablishDiscourseOverview]
			[Owner] [DiscourseUnderstanding](FR-212)
			[Procedure]
				Establish a preliminary understanding of what the
				discourse as a whole conveys.
			[Rule]
				- Interpret the discourse as a whole.
				- Keep preliminary interpretations revisable.
				- Prioritize further interpretation that other
				  interpretations depend upon.
			[Output]
				A preliminary account of the discourse's overall meaning.
			[Next]
				[ResolveDiscourseReferences](FR-225)
					When unresolved references require clarification.
				[DetermineDiscourseAttribution](FR-226)
					When discourse attribution requires clarification.
				[InterpretEmbeddedAttitudes](FR-222)
					When embedded mental attitudes require interpretation.
				[IdentifyPresuppositions](FR-227)
					When background presuppositions require interpretation.
				[EstablishDiscourseRelations](FR-228)
					When relationships between discourse units require interpretation.
</cognitive_recruitment>
